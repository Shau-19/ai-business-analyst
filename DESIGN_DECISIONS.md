# AI Business Analyst: design decisions, inside out

This document explains why the analyst is built the way it is. Each section answers the same questions: what was built, why, what was tried or rejected first, what it costs, and what evidence supports it.

The code is the reference for exact behaviour. This document is the map: why each piece exists and where it breaks.

---

## 1. What the system does

You upload messy business files: spreadsheets, PDFs, Word documents and text. You then ask questions in plain language and get answers backed by the data, with the evidence shown.

```
Upload ─► read (any encoding/delimiter) ─► clean ─► SQL table      (spreadsheets)
                                              └──► text chunks      (everything) ─► BM25 + FAISS index
Ask    ─► route ─┬─ SQL           numbers, counts, rankings          (SQL agent, read-only)
                 ├─ Documents     facts stated in text               (hybrid retrieval + rerank)
                 ├─ Hybrid        a number and its explanation       (both, merged)
                 ├─ Why analysis  "why is X lower in Y?"             (driver analysis, no LLM maths)
                 ├─ Multi-step    one fact needed to find another    (investigator)
                 └─ Forecast      future values of a measure         (Prophet)
Overview ─► KPIs, charts, data health, suggested questions          (computed, no LLM)
```

Four parts carry most of the engineering:

1. **Reading and cleaning** files that were never meant for a machine (§2).
2. **The SQL path**, which has to be both right and safe (§4).
3. **The "why" analyst**, which explains a gap without inventing causes (§8).
4. **The investigator**, which chains lookups across documents and data (§7).

A rule runs through all of them: **the LLM writes and plans; code computes, checks and decides.** Every number shown comes from SQL or pandas, never from a model's arithmetic.

---

## 2. Reading and cleaning real files

### Reading ([parsers/hybrid_csv_processor.py](parsers/hybrid_csv_processor.py) `_read_frame`)

| Decision | Why |
|---|---|
| Try `utf-8-sig`, then `cp1252`, then `latin-1` | European exports are cp1252 (`Chloé`, `€`). A Byte Order Mark (BOM) from Excel's "CSV UTF-8" would otherwise end up inside the first column name. |
| Sniff the delimiter among `, ; \t \|` | A `;`-separated file read as `,` becomes one long column. That was the most common silent failure in the test pack. |
| Excel by extension; first sheet only | Multi-sheet workbooks are common, but joining sheets automatically is guesswork. Only the first sheet is imported, and the test plan says so. |
| Specific errors for empty, binary, headers-only and scanned files | "Upload failed" teaches nothing. "Has column headers but no data rows" or "looks like a scanned image; run OCR and upload again" tells the user what to do. |

### Cleaning ([tools/data_clean.py](tools/data_clean.py))

Cleaning returns the cleaned frame **plus a report**. The UI's Data health panel shows the report, so every change is visible and nothing is fixed silently.

| Step | Decision | Why / what went wrong first |
|---|---|---|
| Numbers | Strip `$`, `€`, `,`, `units`, `%`; percentages become fractions (0–1) | `"15%"`, `0.15` and `"15"` all appear in one discount column. The SQL prompt is told the column is a fraction. |
| Duplicates | Removed **only when a row key exists** (an ID-like column, or a unique text column containing digits) | The first version de-duplicated every identical row. On a key-less survey file it deleted 93 of 101 rows, all of them legitimate repeats. Without a key, identical rows are kept and reported as `identical_rows_kept`. |
| Typos in categories | Merge a rare value into a common one only for a single-letter difference in a word of 6+ characters with the same first letter (`Enginering` → `Engineering`, `Nrth` → `North`) | Broader fuzzy matching merged real categories. This rule is narrow on purpose; it misses some typos rather than merging two real values. |
| Text | `html.unescape`, trim, collapse whitespace | Real exports contain `&#39;`. The clothing-reviews dataset needed this. |
| Extremes | Flagged (not deleted) when more than 12 robust SDs (MAD) from the median, and only if they are under 2% of values | `9,999 units` in a column whose typical value is 13 is a typo. If extremes are common, they're a real pattern and aren't flagged. Charts and KPI trends then show "excludes 3 extreme values". |

**Trade-off:** every cleaning rule is a guess about what the author meant. The answer is to keep the rules narrow and the report visible, not to clean aggressively.

### Dual storage

Each spreadsheet is stored twice:
- **As a SQL table** (`upload_<conversation>_<file>`), for exact numbers.
- **As text chunks** in the session's retrieval index, so the router can see which words belong to which file.

Documents are stored only as chunks. Chunks are 1,000 characters with 200 overlap for prose, 10,000 for structured rows, and capped at 5,000 per upload.

---

## 3. Routing: which engine answers

The orchestrator ([agents/orchestrator.py](agents/orchestrator.py)) runs a cascade. The cheap rules come first and the LLM classifier comes last:

1. Greetings and general questions, or no uploads → general LLM answer.
2. Forecast words with a spreadsheet present → forecast.
3. Only documents uploaded → documents.
4. A chart request → SQL.
5. **Vocabulary match.** Words found only in spreadsheet chunks route to SQL; words found only in documents route to documents. Spreadsheet column names are pinned to the SQL side.
6. Comparison or causal words ("compare", "why", "versus") → hybrid.
7. A keyword router, then an LLM classifier as the last resort.

After classification, two specialist routes can take over:
- **"Why" questions** with data go to driver analysis (§8).
- **Questions that need several lookups** go to the investigator (§7).

| Decision | Why |
|---|---|
| Rules before the LLM | Rules are free, instant and deterministic. The LLM classifier is the fallback, not the default. |
| Vocabulary built from the uploaded files, not a fixed list | "AttendancePct" should route to SQL because it is a column in *this* upload, not because someone listed it. |
| A hybrid question with only spreadsheets goes to SQL | Bug found by test: "Which channel has the best revenue-to-spend ratio?" answered **Events** instead of **Email**. The retrieval side fetched one raw row, and the merge step let that row override the correct `SUM/SUM`. With no documents there is nothing to merge, so SQL answers alone. |

**Trade-off:** keyword layers are brittle on unusual phrasing. The test suites pin the routing of representative questions so a change shows up as a failed test, not a wrong answer.

---

## 4. The SQL path: right and safe

[agents/sql_analyst.py](agents/sql_analyst.py) and [tools/sql_executor.py](tools/sql_executor.py).

### Getting the number right

- **Annotated schema.** The prompt's schema says "fraction 0–1" for percentage columns and "N empty" for sparse columns. Without that, revenue came out 3% off, because discounts were applied as whole numbers and blanks were treated as zero. Two prompt rules followed: `COALESCE` discounts, and filter free text with `LIKE` on the word stem.
- **Value rewriter** ([tools/column_value_index.py](tools/column_value_index.py)). The LLM writes `WHERE Region = 'west'`; the data says `West`. Literals are rewritten to the real spelling by fuzzy match. The match is skipped for `%` patterns and for date- or number-like literals, and requires a length ratio of at least 0.75.
  - *First failure:* "orders in December 2024" returned 0, because the rewriter "corrected" a date literal into a category value.
- **Named values must be applied.** If the question names a value that exists in the data ("West") and it appears in neither the SQL nor its rows, the answer is withheld as "not available". Otherwise a query on a table without a region column returns the national total, worded as West's. (Found by the multi-hop evaluation, §7.)
- **Fast path.** A result that is exactly one number gets a template sentence instead of an LLM explanation. It's faster, and the LLM can't misquote it.
- **"Not available" is a sentinel, not an answer.** A refusal is passed on as such, never dressed up as a result.

### Keeping it safe

LLM-written SQL is untrusted input. There are three independent guards in [database/db_manager.py](database/db_manager.py), so no single bug opens the database:

1. **Read-only statement guard.** Only `SELECT`/`WITH` statements; no writes and no multiple statements.
2. **SQLite authorizer per request.** A query may read only *this conversation's* tables.
   - CTEs and subqueries are allowed (their reads have no database name).
   - `ATTACH` and `DETACH` are denied.
   - `PRAGMA table_info` is allowed only on the session's own tables.
   - Another user's table returns "not available", not an error message that would reveal the table exists.
3. **Timeout.** A progress handler aborts after `SQL_TIMEOUT_S` (default 20 s), so a runaway cross join can't hang a worker.

**Why the authorizer rather than prompt instructions:** "only query these tables" in a prompt is a request; the authorizer enforces it. It's tested with hostile queries in [tests/unit/test_sql_safety.py](tests/unit/test_sql_safety.py).

---

## 5. Document retrieval (single-shot)

[agents/session_rag.py](agents/session_rag.py).

```
question ─► BM25 (k=10) + FAISS (k=10), weights 0.5/0.5 ─► dedupe ─► cross-encoder rerank ─► top 3 ─► answer
                                                    └─ top score < −8 ─► LLM query expansion, retry once
```

| Decision | Why |
|---|---|
| BM25 + dense, not dense alone | Dense retrieval returns a smooth near-miss for exact terms (IDs, product names, "₹18 lakh"). BM25 catches the exact token. |
| Cross-encoder rerank (`ms-marco-MiniLM-L-6-v2`) | The ensemble finds candidates; the cross-encoder reads question and passage together and orders them much better. |
| `all-MiniLM-L6-v2` embeddings on CPU | Small, fast, free, and good enough for English business text. See §15 for the cost. |
| Lazy query expansion | Only when the best rerank score is below −8 (the question is phrased unlike the document). Always expanding added latency and noise to questions that already matched. |
| Hallucination guard | If both the top and average rerank scores are below −10 (relaxed by 0.5 per extra document, at most 2), answer "not available" without calling the LLM. A model refusal after retrieval is also treated as not found, with no source cited. |
| One index per conversation, 50 kept in memory (LRU) | Uploads are private to a conversation. Only the FAISS index is saved to disk; everything else is rebuilt from its docstore on restart. Before that, a restarted server crashed BM25 on every query. |

**Where this design stops:** it is single-shot. One question gives one retrieval and the top 3 chunks. That can't follow a fact from one file into another, and one long file can crowd the others out of the top 3. §7 exists because of these limits.

---

## 6. Hybrid answers: a number and its explanation

For "compare West ratings with what the Q3 review says":
- SQL and retrieval run **concurrently**.
- A synthesis prompt merges the two answers, with fixed rules:
  - SQL is authoritative for numbers.
  - For "why" questions, state what the data shows.
  - Never mention SQL or "the document".
  - Drop empty (`None`) groups.

| Decision | Why |
|---|---|
| Judge the SQL side by its rows, not its prose | For a "why" question, the SQL explanation often said "not available" even though the query returned exactly the comparison needed. The rows were being thrown away. |
| Partial answers | If only one side has data, say which side is missing rather than guessing the other half. |

---

## 7. Multi-step investigation (the investigator)

[agents/investigator.py](agents/investigator.py). The newest part, built to close the gaps in §5.

### The problem, with real questions from the test set

- **One fact needed to find another.** "How many orders came from the region that switched to SwiftShip in June 2024?" The region (West) is in a PDF; the count (222) is in a spreadsheet. Single-shot retrieval answered "not available".
- **Three hops.** "Who is the account manager at the courier taking over the region with the lowest ratings?" needs three facts: West (from the Q3 review), then BlueDart Express (from the meeting notes), then Arjun Rao (from a later update).
- **Files that disagree.** The meeting notes say BlueDart starts on 1 January 2025; a later update says 1 February. Single-shot answered with one date and didn't mention the other.

### The pipeline

```
plan ──► step s1 (documents | data) ──► step s2 uses {s1} ──► … (max 4) ──► write answer ──► check numbers
           │ per-file retrieval            │ SQL agent + result check
           │ quote must be in the passage  │ bridged value matched to the data's spelling
           │ names must exist in the files │
           └ found / not found / conflicting / blocked, with confidence
```

| Decision | Why | Trade-off |
|---|---|---|
| **The LLM plans in JSON; code validates the plan** | Steps are renumbered `s1..sN`. A step may only use earlier steps and a source the session has. Anything else rejects the plan and the question takes the normal route. | One extra LLM call for every question in a session with documents. |
| **Every file is searched** | Candidates come from BM25 and FAISS over document chunks, *plus* the 2 best dense matches inside each file. The cross-encoder scores them all, and each file keeps its best chunk before the rest fill by score (6 passages at most). | More passages make a longer prompt. 8 passages was measurably slower; 6 is the compromise. |
| **File names are removed from document steps** | The planner wrote "According to 05_Q3_Review.pdf, …" and the extractor then ignored the other files. That hid both the third hop and the conflicting date. | None found. |
| **Quotes must appear in the passage word for word** (case, punctuation and spacing ignored) | The first version allowed fuzzy matches, and a unit test showed "from 1 **February** 2025" passing against a passage that says "1 **January**". For a system meant to surface conflicts, that's the worst place to be lenient. | A model that paraphrases its quote loses a correct claim. The step then says "not found" rather than overclaiming. |
| **Numbers in a claimed value must be in its passage**, as digits or words | Blocks a misread figure attached to a real quote. "Twelve" counts as 12: the first version rejected a correct claim because the PDF spells the number out. | Number words above 100 aren't mapped. |
| **Names in a step must exist somewhere in the documents** | "What did the CEO say about SwiftShip?" was answered with a real meeting decision attributed to a CEO who appears in no file: a false premise turned into a false attribution. Now the step stops with "None of the documents mention CEO". | A synonym (the file says "chief executive") reads as missing. The system then says "not found", which is the safe direction. |
| **Conflict = the extractor says the passages disagree *and* there are two different values from two different files** | The LLM alone over-reports ("1 Jan" vs "1 January"). Value comparison alone can't tell formatting from substance. Requiring both cuts each one's failure mode. | Two genuinely different values *within one file* aren't flagged. |
| **Bridged facts are matched to the data's spelling** | The document step answered "West region"; the SQL step then filtered `Region = 'West region'` and found 0 rows. The longest category value in the data contained in the answer as whole words wins ("West region" → `West`). The trace records the substitution. | Only categorical columns with 200 or fewer distinct values are used. |
| **A data step's result is checked against the question**, twice | "West's Paid Social spend in August" ran SQL without any region filter (the marketing data has no region) and returned the national total, worded as West's. **(1) Deterministic:** a value the question names that exists in the data ("West") but appears in neither the SQL nor its rows means the query answered a different question. This check also guards the ordinary SQL route, where the bug was first seen. **(2) A checking prompt** rejects results that ignore a condition the values check can't see. | The checking prompt can be too strict: it rejected a correct "lowest region" query that returned only one row, until its prompt said that is fine. The values check only knows capitalised category values. |
| **Confidence = the weakest step.** Any gap or conflict makes the whole answer *low*. Document steps: *high* when the best cited passage reranks ≥ 2 (or is corroborated by a second file), *medium* ≥ −3. Data steps: *high*. | A chain is only as strong as its weakest link, and a wrong answer delivered with confidence is worse than no answer. | These are ordinal levels, not probabilities. The thresholds come from the cross-encoder's typical range; the evaluation (§16) shows how well they separate right from wrong. |
| **The answer's language is named explicitly** | "Reply in the language of the question" produced a Spanish answer to an English question. A plain-ASCII question is answered in English; anything else uses the language detector. | A non-English question in Latin script without accents (e.g. some Hinglish) is answered in English. |
| **The final answer may contain only numbers the steps produced** | The writer is free to phrase; any number not found in the step answers, quotes or SQL rows makes the system replace the answer with a plain template. | Single digits and years are exempt (list markers, "out of 5"). Otherwise this guard replaced good answers. |
| **When the investigator runs:** in sessions with documents, when the plan has 2+ steps, or 1 document step and 2+ documents | A single document lookup across several files still benefits: every file is searched and conflicts are flagged. A single data step stays with the SQL route, which also draws charts. | Answers take longer (§16). |

### Worked example (from the evaluation)

> **How many orders in the order data came from the region that switched to SwiftShip Logistics in June 2024?**

| Step | Source | Asked | Found | Evidence |
|---|---|---|---|---|
| s1 | documents | Which region switched to SwiftShip Logistics in June 2024? | West region | "In June 2024 the West region moved its last-mile deliveries to a new courier, SwiftShip Logistics" (Q3 review PDF), confirmed by the meeting notes |
| s2 | data | How many orders have Region equal to "{s1}"? | 222 | "West region" matched to data value `West`; `SELECT COUNT(*) … WHERE "Region" = 'West'` |

**Answer:** 222 orders, high confidence. The single-shot route answered "This information is not available in the uploaded documents."

### What the UI shows

Every multi-step answer carries a **"How this was found"** panel. For each step it shows:
- the question it asked;
- its status, as an icon plus a label (never colour alone);
- the exact quote and file, or the SQL;
- for a step that found nothing, what it couldn't find and which files it searched.

The panel is saved with the message, so it survives a reload.

---

## 8. The "why" analyst (driver analysis)

[tools/driver_analysis.py](tools/driver_analysis.py). For "Why is customer rating lower in West?", one `GROUP BY` isn't an explanation. The analyst compares the segment with the rest on *every other column*.

### How it works

1. **Parse the question** into metric, segment or period, and direction, with heuristics:
   - synonyms;
   - revenue derived as units × price × (1 − discount);
   - yes/no columns become a rate (`Churn = Yes` becomes "churn rate");
   - plural-tolerant matching ("Sales Representatives" matches the value "Sales Representative").
   
   If the heuristics fail, an LLM parse is used, but it is validated against the real column names.
2. **Check the premise.** If West actually has the *highest* rating, the answer says so and stops. Test: "Why is profit lower in [the best region]?" must start with "[region] has the highest…".
3. **Turn every column into binary features:** categories, numeric bands, free-text words, and word **themes**.
4. **Score each feature's contribution** to the gap:

   ```
   effect = (share in segment − share in rest) × (mean metric with − mean without)
   ```
   
   A feature is kept only if the share difference isn't noise: |z| ≥ 2 for categories, ≥ 3 for text and themes.
5. **Remove features that are true by definition:**
   - **Structural:** present in 0% or ≥ 99.5% of the segment, or in ≥ 99.5% of the rest. "Class: Trend" is 100% of the Trend department, so it explains nothing.
   - **Outcome proxies:** |r| ≥ 0.7 with the metric. "Recommended = No" doesn't explain a low rating; it *is* one.
6. **Report the top 4 drivers** and how much of the gap they explain, using a counterfactual over the top 3.

### Text themes without word lists

The words in a free-text column are embedded and clustered hierarchically (cosine, average linkage). Every node of the tree with ≤ 40 words, covering 3–70% of rows, is a candidate theme: "damaged, cracked, broken" groups itself.

**What was rejected, and why:** the first version had a hand-written problem lexicon. It matched the planted test data suspiciously well, because I wrote both. A stem like "wobbl" was in the list *because* it was in the fixture. That is circular validation. The lexicon was removed and the analyst was validated on four public datasets it was never built around (§16).

### Trade-offs

- **It finds associations, not causes.** The wording says "is linked to", never "causes".
- **Themes are word-based.** "Not damaged" contains "damaged", and negation isn't handled.
- **The embedder is English-only** (MiniLM). Themes in other languages are weak.

---

## 9. Forecasting

[agents/forecast_agent.py](agents/forecast_agent.py), using Prophet.

The decision that mattered: **rows are not time points.** An orders file has many rows per day. Feeding them to Prophet forecast noise. `_to_period_series` first decides what the series is:

| Situation | Treatment |
|---|---|
| Evenly spaced unique dates, no clock times | Use as is. |
| Anything else | Drop extreme values (same rule as cleaning), then resample by span: > 120 days → monthly, > 21 → weekly, otherwise daily. |
| Aggregation | Sum, except columns whose name signals an average (rating, score, satisfaction, NPS, hours, minutes, stars) → mean. |
| Last month incomplete (daily or weekly data ending before day 25) | Dropped, so a partial month doesn't look like a crash. |

Each step is reported in the answer, e.g. "Totalled per month: 48 rows → 12 months."

**Trade-off, stated openly:** sum vs mean is decided by the **column name**. A column called "Amount" that is really an average will be summed.

---

## 10. The Overview (no LLM)

[tools/data_profile.py](tools/data_profile.py) computes KPI tiles, charts, data health and suggested questions directly from the data:
- **KPI change compares the latest period with the previous one.** The first version compared first with last, which over a year mostly measures seasonality.
- **"Typical values" exclude flagged extremes**, and the chart subtitle says so.
- **ID columns are detected** (name patterns plus uniqueness) and never charted as measures.
- **The suggested "why" question** prefers a rating or score measure and skips price, cost, age and discount, which rarely make a meaningful "why".

---

## 11. The LLM layer

[utils/llm.py](utils/llm.py) builds every model through one factory:
- **Primary:** Groq `openai/gpt-oss-120b`.
- **Fallback:** OpenAI `gpt-4.1-mini`, via `.with_fallbacks()`.

| Decision | Why |
|---|---|
| One factory | Provider, model, temperature and fallback are decided in one place. Swapping to a self-hosted model is a change to one file. |
| Temperature 0 for routing, planning and extraction; 0.1 for synthesis; 0.7 for chat | Decisions should repeat; prose can vary. |
| Friendly errors | A rate limit or missing key becomes "check GROQ_API_KEY / OPENAI_API_KEY", not a stack trace in the chat. |

**Trade-off:** both providers are hosted APIs. Every answer depends on a third party's availability and rate limits, and the data leaves the machine. See §17.

---

## 12. API and platform

FastAPI ([main.py](main.py)).

| Decision | Why |
|---|---|
| Optional access keys (`API_KEYS`) and a daily query quota (`DAILY_QUERY_LIMIT`) | A public demo with an LLM bill needs both. Without keys the app runs in open demo mode. |
| Per-IP rate limits | Upload 10/min, query 30/min, stream 20/min, silent 60/min. Uploads trigger indexing, the most expensive operation. |
| Request bounds | A question is 1–2,000 characters and not blank; an upload has a size cap (`MAX_UPLOAD_MB`). An unbounded question goes straight into the prompt and burns the token budget. |
| Background indexing with a status endpoint | Uploading returns immediately; the UI polls `/processing-status`. |
| Delete removes everything | Chat history, vector index, SQL tables and the original uploads on disk. "Delete" must not leave the user's data behind. |
| `/health` | A cheap liveness probe for the host's health check and the frontend's wake screen. |
| A2A registry and an MCP tool server | Agents talk through one registry rather than calling each other directly, and the tools can be exposed over MCP. *Honest note:* everything runs in one process today. The protocol layer buys a clean boundary, not distribution. |

**Known gap:** the data-read endpoints (profile, dashboard, status) don't require a key. They are keyed by an unguessable conversation ID, which is weaker than authentication.

---

## 13. The web app

React + Vite in [web/](web/), kept separate from the original single-file [static/index.html](static/index.html), which still works.

| Decision | Why |
|---|---|
| Hash routing (`#/app`) | The build is static and can be served from any host without rewrite rules. |
| The access key lives in the browser's `localStorage`, never in the bundle | Shipping a key in JavaScript would publish it. |
| Server-sent events for answers | The routing label and chart arrive first; the text follows. *Honest note:* the backend computes the whole answer, then re-streams it word by word. It feels live, but it isn't token streaming from the model. |
| "Fern & Co." palette | Chosen from nine candidates that were all checked with a contrast and colour-blindness validator (text ≥ 4.5:1, body ≥ 7:1, chart series distinguishable under colour-vision deficiency, in both light and dark mode). |
| Status shown as icon + label | Data health, step status and confidence never rely on colour alone. |
| Wake screen | On a host that sleeps, the first request waits while the server boots. The app pings `/health` with a spinner, elapsed time and stage messages instead of showing errors. |

---

## 14. Deployment

The plan is the frontend on **Vercel** (static, never sleeps) and the backend on **Render**, defined in [render.yaml](render.yaml).

| Decision | Why |
|---|---|
| The backend is not on Vercel serverless | About 1–1.5 GB of ML dependencies against a 250 MB function limit. The disk is ephemeral (SQLite, FAISS and uploads would vanish). Indexing that runs after the response would be killed. Models would reload on every cold start. |
| CPU-only torch wheel | The default Linux wheel pulls about 2.5 GB of CUDA libraries the server can't use. |
| Models downloaded during the build (`HF_HOME` inside the project) | A cold start reads them from disk instead of downloading them again. |
| Windows-only packages marked `sys_platform == "win32"` | `pywin32` and friends have no Linux build and broke the install. |

**Risk:** Render's free plan has 512 MB of RAM. Torch, two transformer models and Prophet sit at about that limit. The fallback is a bigger plan, or Hugging Face Spaces (16 GB).

---

## 15. Multilingual

- The question's language is detected. Short Latin-script questions default to English, because detection is unreliable under 4 words. Hindi, Chinese, Japanese, Korean and Arabic are detected by script.
- SQL answers and multi-step answers are written in the question's language.
- The planner writes its steps in English, so retrieval over English documents still works for a Hindi question. The evaluation includes one: the single-shot route failed it, the investigator answered it in Hindi.

**Limit:** retrieval and themes use an English embedding model. Documents in other languages are retrieved mostly through BM25's exact tokens.

---

## 16. Testing and evaluation: what each number measures

### Test layers

| Layer | Command | What it checks |
|---|---|---|
| Unit (336) | `pytest` | Cleaning, SQL safety, file reading, profile and charts, driver analysis, investigator logic with fake LLMs. No network. |
| API (50) | `pytest -m api` (needs a running server) | Every endpoint, auth, quotas, rate limits, uploads of every file type, deletion. |
| LLM (27) | `pytest -m llm` | Real answers to real questions, including routing, "why" analysis, false premises and multi-step answers. |
| Real datasets (14) | `python tests/realdata/fetch.py` then `pytest -m realdata` | The analyst on 4 public datasets it was never built around. |
| Multi-hop evaluation | `python tests/multihop/run_eval.py` | Single-shot vs investigator, side by side (below). |

### Real-dataset validation

Each expected value is computed with plain pandas inside the test, and each checks a *documented* finding about that dataset:

| Dataset | Rows | Documented finding the analyst must reproduce |
|---|---|---|
| IBM Telco churn | 7,043 | Fiber customers churn more: higher monthly charges, no online security or tech support. "No internet service" is excluded as structural. |
| IBM HR attrition | 1,470 | Sales attrition comes from Sales Representatives (39.8%): junior and low-paid. |
| Superstore (Canada) | 8,399 | Tables are the loss-makers inside Furniture (shown as −$, not "$-"). |
| Women's clothing reviews | 23,486 | The Trend department rates lowest; its reviews talk about fit and returns. "Recommended" is excluded as an outcome proxy. |

### Multi-hop evaluation

[tests/multihop/run_eval.py](tests/multihop/run_eval.py) loads one session with 7 files:
- 3 spreadsheets: orders, marketing, employees;
- 3 documents from the manual test pack: Q3 review PDF, meeting notes DOCX, returns policy TXT;
- a later logistics update ([08_Logistics_Update_Dec2024.txt](tests/multihop/08_Logistics_Update_Dec2024.txt)) that contradicts the meeting notes on 2 facts and adds a third hop.

It asks 18 questions ([questions.json](tests/multihop/questions.json)) twice:
- once with `investigate=False`, the single-shot routing in §3–§6;
- once with the investigator.

Data answers were computed with pandas on the cleaned files. "Evidence recall" is the share of the gold files the answer cites.

**Final run (code as committed), [results/20261203-141700.json](tests/multihop/results/20261203-141700.json):**

| Question type | Single-shot | Investigator |
|---|---|---|
| doc → doc | 2/3 | 3/3 |
| doc → doc → doc | 1/1 | 1/1 |
| doc → data | 1/4 | 4/4 |
| data → doc | 2/2 | 2/2 |
| conflicting files | 0/2 | 2/2 |
| unanswerable | 3/3 | 3/3 |
| single lookup (control) | 2/2 | 2/2 |
| doc → doc, asked in Hindi | 0/1 | 1/1 |
| **Total** | **11/18** | **18/18** |
| Evidence recall | 0.73 | 1.00 |
| Median seconds per answer | 1.5 | 11.4 |

**How it got there.** Each run's failures were read step by step in the trace, and fixed by a general rule, not a per-question patch:

| Run | Single-shot | Investigator | What the failures were, and the fix |
|---|---|---|---|
| 2 | 8/18 | 11/18 | Steps named files and hid other files; "Twelve" ≠ 12; a CEO no file mentions; an over-strict data check. Also a **test-harness bug**: a crashed earlier run was still alive and its cleanup deleted the shared session mid-run. Fixed with a fresh session ID per run. |
| 3 | 7/18 | 16/18 | An English question answered in Spanish; SQL dropping the "West" filter (on both paths). |
| 4 | 11/18 | 18/18 | None. |

**Read these numbers carefully:**
- **The single-shot score moves between runs (7–11/18) with no code change to it.** That is LLM variance, and it's why one run proves little.
- **Single-shot improved in run 4 partly because of the investigator work:** the SQL "named value must be applied" check (§4) now guards both paths.
- **Confidence:** in run 4, every *high* answer (11/11) was correct. *Low* answers (4/4) were also correct, because here *low* means "the answer reports a gap or a conflict", not "probably wrong". The levels separate *settled* from *contested*. They are not yet a calibrated probability of being right.
- **Latency** varied by run (median 11–33 s) with the LLM provider's load. The investigator makes 3–7 LLM calls per question against 1–2 for single-shot.

### What these numbers do *not* show

- **The multi-hop set is 18 questions that I wrote,** over documents I generated. It is a regression check and a sanity check, not a benchmark.
- **One run per mode.** LLM answers vary between runs, and a different run can move a question either way.
- **The scorer is regex-based.** It has already produced one false failure (a non-breaking hyphen in "2‑year"), fixed by normalising text before matching.

---

## 17. Open problems: what this design does and does not solve

### 17.1 Retrieval that knows what it missed
- **Solved, partly.** Every document step lists the files it searched, and each file gets a fair share of candidates. A step that finds nothing says so instead of answering from the closest chunk.
- **Not solved.** Recall isn't bounded. Nothing estimates how much relevant text exists that wasn't retrieved. The next steps would be:
  - estimate the unseen relevant set from how much BM25 and dense results overlap;
  - check whether relevance scores are still high at the cutoff;
  - check metadata coverage ("documents about entity X in period T exist, but none were retrieved").

### 17.2 Multi-hop reasoning across sources
- **Solved.** Up to 4 planned steps across documents and data, with facts carried forward and mapped to the data's spelling.
- **Not solved.**
  - The plan is fixed up front: a step that finds something unexpected can't trigger re-planning.
  - Steps without dependencies run in parallel; dependent ones wait.

### 17.3 Contradictions surfaced, not averaged
- **Solved.** Two different values from two files are shown side by side, each with its source.
- **Not solved.**
  - The system doesn't decide which file wins. A dated update arguably supersedes older meeting notes, but the answer only says which file is newer when the model notices.
  - Disagreements within one file aren't detected.

### 17.4 Uncertainty that survives the chain
- **Solved.** Confidence is per step and the chain takes the weakest; any gap or conflict makes the answer *low*.
- **Not solved.**
  - These are three ordinal levels from heuristic thresholds, not calibrated probabilities.
  - Source reliability isn't modelled: a policy document and a meeting note count the same.
  - The calibration evidence is one table on 18 questions.

### 17.5 Work longer than one context window
Not addressed. Each question is independent. There's chat history, but no case file of entities, claims and open questions carried across a long investigation.

### 17.6 Messy, multilingual text
- **Covered:** messy *structure* (encodings, delimiters, typos, extremes).
- **Weaker:** messy *language*. The embedder is English, themes don't handle negation, and the same entity written several ways is only reconciled for categories in the data (§7), not across documents.

### 17.7 Self-hosted, no external APIs
Not yet. Every LLM call goes to Groq or OpenAI. The factory in §11 is the single place to swap in a self-hosted model (vLLM or Ollama serving an open-weight model). The embedding and reranking models already run locally.

### 17.8 Smaller known limitations
- **Latency.** The investigator's median answer is several times slower than single-shot, dominated by LLM calls.
- **Sum vs mean by column name** in forecasting (§9).
- **Data-read endpoints** have no key check (§12).
- **Word-by-word re-streaming,** not true token streaming (§13).
- **Orphaned upload folders.** Conversations created before delete-cleanup existed left folders on disk.
