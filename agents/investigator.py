# agents/investigator.py
"""
Multi-hop investigation across everything in a session: text documents and
spreadsheets.

Single-shot RAG answers from the 3 chunks most similar to the whole question.
That fails when the answer needs a fact that only an earlier lookup reveals
("the courier that replaced SwiftShip" -> BlueDart -> its account manager),
when one long document crowds the others out of the top 3, and when two files
disagree (the LLM silently picks one). This module:

  1. plans    the question into 1-4 steps, each asking one thing of one kind
              of source ("documents" or "data"); a later step can use an
              earlier answer through a {s1} placeholder
  2. searches every document separately, so each file gets a fair share of
              the candidates before reranking (documents steps), or runs the
              SQL analyst on the session's tables (data steps)
  3. extracts a short answer plus verbatim quotes; a quote that is not in its
              passage is dropped, and a step with no surviving quote is "not
              found" rather than an unsupported answer
  4. records  per step: found / not found / conflicting / blocked, the files
              searched, and a confidence level; the chain is only as strong as
              its weakest step
  5. writes   the final answer from the step results only, and rejects it for
              a deterministic one if it contains a number no step produced

Everything is returned in result["investigation"] so the UI can show how the
answer was reached.
"""

from __future__ import annotations

import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from utils.logger import logger

MAX_STEPS = 4
POOL_K = 30            # candidates per retriever before reranking
PER_DOC_K = 3          # best chunks kept per document
MAX_PASSAGES = 6       # passages shown to the extractor (prompt size drives latency)
# Cross-encoder (ms-marco MiniLM) logits. Relevant passages usually score > 0.
HIGH_SCORE = 2.0
MEDIUM_SCORE = -3.0
STRUCTURED_EXT = (".csv", ".xlsx", ".xls")
LEVELS = ["low", "medium", "high"]


# ── small helpers (pure, unit-tested) ────────────────────────────────────────

def parse_json(text: str) -> Optional[dict]:
    """First JSON object in an LLM reply (tolerates code fences and prose)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def validate_plan(raw: Optional[dict], has_docs: bool, has_data: bool) -> Optional[List[dict]]:
    """
    Turn the planner's JSON into a safe list of steps, or None.
    Steps get ids s1..sN in order; a step may only use earlier steps, and only
    a source kind that the session actually has.
    """
    if not raw or not isinstance(raw.get("steps"), list):
        return None
    steps, idmap = [], {}
    for i, s in enumerate(raw["steps"][:MAX_STEPS]):
        if not isinstance(s, dict):
            return None
        ask = str(s.get("ask") or s.get("question") or "").strip()
        src = str(s.get("source") or "").strip().lower()
        src = {"document": "documents", "docs": "documents", "text": "documents",
               "sql": "data", "table": "data", "tables": "data"}.get(src, src)
        if not ask or src not in ("documents", "data"):
            return None
        if (src == "documents" and not has_docs) or (src == "data" and not has_data):
            return None
        new_id = f"s{i + 1}"
        idmap[str(s.get("id") or new_id)] = new_id
        steps.append({"id": new_id, "ask": ask, "source": src, "uses": s.get("uses") or []})
    if not steps:
        return None
    for i, s in enumerate(steps):
        uses = [idmap.get(str(u), str(u)) for u in s["uses"] if str(u)]
        # placeholders written in the text count as uses too
        for ph in re.findall(r"\{(\w+)\}", s["ask"]):
            if idmap.get(ph, ph) not in uses:
                uses.append(idmap.get(ph, ph))
        earlier = {f"s{j + 1}" for j in range(i)}
        if any(u not in earlier for u in uses):
            return None
        s["uses"] = uses
        s["ask"] = re.sub(r"\{(\w+)\}", lambda m: "{" + idmap.get(m.group(1), m.group(1)) + "}", s["ask"])
    return steps


def strip_file_names(ask: str, files: List[str]) -> str:
    """
    "According to 05_Q3_Review.pdf, which region..." -> "which region...".
    A documents step searches every file; naming one makes the extractor
    ignore the others, which hides both the next hop and any disagreement.
    """
    out = ask
    for f in sorted(files, key=len, reverse=True):
        stem = f.rsplit(".", 1)[0]
        for name in (f, stem):
            pat = re.escape(name)
            out = re.sub(rf"(?i)\b(according to|in|from|per|as stated in)\s+(the\s+)?{pat}(\s+(document|file))?\s*,?\s*",
                         "", out)
            out = re.sub(rf"(?i)\(\s*{pat}\s*\)|\b{pat}\b", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" ,")
    return out[:1].upper() + out[1:] if out else ask


def fill_placeholders(ask: str, answers: Dict[str, str], uses: List[str]) -> str:
    """Put earlier answers into the step text; uses without a placeholder are appended."""
    out = re.sub(r"\{(s\d+)\}", lambda m: answers.get(m.group(1), m.group(0)), ask)
    missing = [answers[u] for u in uses if u in answers and "{" + u + "}" not in ask
               and answers[u].lower() not in out.lower()]
    if missing:
        out += " (" + "; ".join(missing) + ")"
    return out


def match_data_value(answer: str, values: List[str]) -> Optional[str]:
    """
    Map a fact found in a document onto the spelling the data uses:
    "West region" -> "West", "the Paid Social channel" -> "Paid Social".
    The longest data value contained in the answer as whole words wins;
    None when no value fits (the answer is then passed on unchanged).
    """
    a = f" {_norm(answer)} "
    best = None
    for v in values:
        nv = _norm(str(v))
        if len(nv) < 2 or nv.isdigit():
            continue
        if f" {nv} " in a and (best is None or len(nv) > len(_norm(best))):
            best = str(v)
    return best


def ignored_values(question: str, sql: str, values: List[str]) -> List[str]:
    """
    Values from the data that the question names ("West") but the SQL never
    uses. The SQL then answers a different question: "West's Paid Social
    spend" ran on a marketing table with no region and returned the national
    total, worded as West's. Only capitalised values of 3+ characters count,
    so ordinary words that happen to be categories ("email") don't trigger it.
    """
    q, s = f" {question} ", _norm(sql)
    out = []
    for v in values:
        v = str(v).strip()
        if len(v) < 3 or not v[0].isupper() or v in out:
            continue
        if re.search(r"(?<![\w])" + re.escape(v) + r"(?![\w])", q) and _norm(v) not in s:
            out.append(v)
    return out


def _norm(s: str) -> str:
    """Lowercase, punctuation and spacing ignored; decimal points inside numbers kept."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"(?<=\d)[.,](?=\d)", "\x00", s)          # protect 3.51 and 1,000
    s = re.sub(r"[^\w%$₹€\x00]+", " ", s).replace("_", " ")
    s = s.replace("\x00", ".")
    return re.sub(r"\s+", " ", s).strip()


def quote_supported(quote: str, passage: str) -> bool:
    """
    A quote counts only if it appears in the passage word for word (case,
    punctuation and spacing ignored). No fuzzy matching: a one-word edit is
    exactly how "1 January" becomes "1 February".
    """
    q = _norm(quote)
    if len(q) < 4 or len(q.split()) < 2:      # one word proves nothing about the claim
        return False
    return f" {q} " in f" {_norm(passage)} "


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORDS.update({"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
                      "eighty": "80", "ninety": "90", "hundred": "100"})


def _with_digits(text: str) -> str:
    """'Twelve new agents' -> 'twelve 12 new agents' so a value of 12 can be checked."""
    return re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b",
                  lambda m: f"{m.group(1)} {_NUMBER_WORDS[m.group(1)]}", text)


def value_supported(value: str, passage: str) -> bool:
    """Every number in a claimed value must be in the passage it came from (as digits or a word)."""
    p = _with_digits(_norm(passage))
    return all(re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d])", p)
               for n in re.findall(r"\d+(?:\.\d+)?", _norm(value)))


# Words that are capitalised for grammar, not because they name something.
_NOT_NAMES = set("""a an the i according which what who whom whose when where why how is are was were
does do did in on at of for from to by with and or but if than then that this these those
calculate find identify list give show name count compare based using per each all any
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday q1 q2 q3 q4 h1 h2 fy""".split())


def unknown_names(ask: str, corpus: str) -> List[str]:
    """
    Names and acronyms in a step ("CEO", "DHL", "Arjun") that appear nowhere
    in the session's documents. A question built on something no document
    mentions has a false premise: answering it anyway invents an attribution.
    """
    corpus = f" {_norm(corpus)} "
    out = []
    words = re.findall(r"[A-Za-z][A-Za-z0-9&'-]*", ask)
    starts = {m.group(1) for m in re.finditer(r"(?:^|[.?!:]\s+)([A-Za-z][\w&'-]*)", ask)}
    for w in words:
        is_acronym = len(w) >= 2 and w.isupper()
        is_name = w[0].isupper() and w not in starts
        if not (is_acronym or is_name):
            continue
        n = _norm(w)
        if n in _NOT_NAMES or len(n) < 2 or n in out:
            continue
        if f" {n} " not in corpus and f" {n}s " not in corpus and not (n.endswith("s") and f" {n[:-1]} " in corpus):
            out.append(n)
    return out


_NUM = re.compile(r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> List[float]:
    out = []
    for m in _NUM.findall(text or ""):
        try:
            out.append(float(m.replace(",", "").replace("−", "-")))
        except ValueError:
            pass
    return out


def unsupported_numbers(answer: str, evidence: str) -> List[float]:
    """Numbers in the answer that appear nowhere in the evidence (rounding allowed)."""
    have = numbers_in(evidence)
    bad = []
    for n in numbers_in(answer):
        if (n == int(n) and 0 <= n < 10) or (1900 <= n <= 2100 and n == int(n)):
            continue   # single digits (list markers, "out of 5", dates) and years
        if not any(abs(n - h) <= max(0.01, abs(h) * 0.005) or abs(n - round(h, 1)) < 1e-9
                   or abs(n - round(h)) < 1e-9 for h in have):
            bad.append(n)
    return bad


def level_from_score(score: float) -> str:
    if score >= HIGH_SCORE:
        return "high"
    if score >= MEDIUM_SCORE:
        return "medium"
    return "low"


def chain_confidence(steps: List[dict]) -> str:
    """A chain is as strong as its weakest step; any gap or conflict caps it at low."""
    if not steps:
        return "low"
    if any(s["status"] != "found" for s in steps):
        return "low"
    return min((s.get("confidence", "low") for s in steps), key=LEVELS.index)


def detect_conflict(claims: List[dict], llm_says_conflict: bool) -> bool:
    """
    A conflict needs the extractor to say the passages disagree AND at least
    two different values from two different files. Either alone is not enough:
    the LLM over-reports ("1 Jan" vs "1 January"), and plain value comparison
    can't tell formatting from substance.
    """
    if not llm_says_conflict:
        return False
    by_value: Dict[str, set] = {}
    for c in claims:
        v = _norm(str(c.get("value", "")))
        if v:
            by_value.setdefault(v, set()).add(c.get("source"))
    if len(by_value) < 2:
        return False
    sources = set().union(*by_value.values())
    return len(sources) >= 2


# ── prompts ───────────────────────────────────────────────────────────────────

PLAN_PROMPT = """You plan how to answer a question from the user's uploaded files.

Text documents (facts stated in prose and tables):
{docs}
Data tables (counts, totals, averages, rankings are computed with SQL):
{tables}

Question: {question}

Split the question into the fewest steps that answer it (1 to 4). Each step asks ONE thing of ONE source:
- "documents": a fact written in the text documents
- "data": a number or ranking computed from the data tables
Each step asks for exactly ONE fact. Never put two questions in one step.
When a step needs an earlier answer, write {{s1}} (or {{s2}}...) where that answer goes.
Ask each step in plain English, specific enough to search for.
Do not name a file in a documents step: every documents step searches all the documents.
Use exactly 1 step when a single lookup in a single source answers the question.

Reply with JSON only:
{{"steps": [{{"id": "s1", "ask": "...", "source": "documents", "uses": []}}, {{"id": "s2", "ask": "... {{s1}} ...", "source": "data", "uses": ["s1"]}}]}}"""

EXTRACT_PROMPT = """Answer ONE question using only the numbered passages.

Question: {ask}

Passages:
{passages}

Reply with JSON only:
{{"found": true or false,
 "answer": "just the answer (a name, value or date) in at most 12 words, no lead-in, or empty",
 "claims": [{{"passage": 1, "quote": "words copied exactly from that passage that state the answer", "value": "the value that passage gives"}}],
 "conflict": true or false,
 "note": "one short sentence"}}

Rules:
- Copy quotes word for word from the passage. Never paraphrase a quote.
- Add a claim for EVERY passage that states an answer, including passages that disagree with each other.
- "conflict" is true only if passages give genuinely different values for the same thing (not just different wording or detail). If they conflict, mention the dates of the passages in "note" when they have them.
- If no passage answers the question, set "found" to false and "claims" to [].
- Do not use outside knowledge."""

DATA_CHECK_PROMPT = """A data question was answered with a SQL query.

Question: {ask}
SQL: {sql}
Result rows (first {n}): {rows}
Analyst's note: {note}

Does the result answer the question with ALL its conditions (for example a region, product, time period or person it mentions)?
If a filter the question asks for (a region, product, period, person) is not applied in the SQL, or the tables don't contain it, the answer is not found.
Returning only the top or bottom row is fine for "which is highest/lowest" questions; extra columns or rows don't matter.

Reply with JSON only:
{{"found": true or false, "answer": "just the value(s) asked for, at most 8 words, no extra detail, or empty", "missing": "which condition the data could not apply, or empty"}}"""

SYNTH_PROMPT = """Write the answer to the user's question from these findings only.

Question: {question}

Findings:
{findings}

Rules:
- Start with the direct answer in one or two sentences; put the key value in **bold**.
- If a finding says the sources disagree, say so and give each value with its file. If one file is clearly newer, say which.
- If a finding was not found or was blocked, say plainly what could not be found. Do not guess it.
- Don't mention steps, findings, SQL, passages or tools. Name files only when sources disagree.
- At most 110 words. Write the answer in {language}."""


# ── the investigator ─────────────────────────────────────────────────────────

class Investigator:
    """
    rag_agent:  SessionAwareRAGAgent (sessions, FAISS store, cross-encoder)
    sql_agent:  SQLAnalystAgent (analyze(question, allowed_tables, conversation_id))
    plan_llm:   deterministic LLM for planning and extraction
    write_llm:  LLM for the final answer
    """

    def __init__(self, rag_agent, sql_agent, plan_llm, write_llm):
        self.rag = rag_agent
        self.sql = sql_agent
        self.plan_llm = plan_llm
        self.write_llm = write_llm
        self._values_cache: Dict[Tuple[str, ...], List[str]] = {}

    def answer_language(self, question: str) -> str:
        """
        Named explicitly: "reply in the question's language" made the model
        answer an English question in Spanish. Plain ASCII is English; anything
        else goes through the detector.
        """
        if question.isascii():
            return "English"
        det = getattr(self.rag, "language_detector", None)
        try:
            code = det.detect_language(question) if det else None
            return det.get_language_name(code) if code else "the language of the question"
        except Exception:
            return "the language of the question"

    def data_values(self, tables: List[str]) -> List[str]:
        """Distinct values of the short text columns in the session's tables (cached)."""
        key = tuple(sorted(tables))
        if key in self._values_cache:
            return self._values_cache[key]
        values: List[str] = []
        db = getattr(self.sql, "db", None)
        for t in tables:
            try:
                df = db.execute_query(f"SELECT * FROM [{t}] LIMIT 5000", allowed_tables=[t])
            except Exception as e:
                logger.warning(f"⚠️  Could not read values of {t}: {e}")
                continue
            for col in df.columns:
                s = df[col]
                if s.dtype != object:
                    continue
                uniq = s.dropna().astype(str).str.strip().unique()
                # categories, not free text or IDs
                if 1 < len(uniq) <= 200 and len(uniq) < 0.5 * max(1, s.notna().sum()):
                    values.extend(u for u in uniq if 0 < len(u) <= 40)
        self._values_cache[key] = values
        return values

    # ── inventory ─────────────────────────────────────────────────────────────

    def inventory(self, conversation_id: str) -> Dict[str, Any]:
        session = self.rag.get_or_create_session(conversation_id)
        docs, data_files = [], {}
        for d in session.get("documents", []):
            src = d.metadata.get("source")
            if not src:
                continue
            if d.metadata.get("source_type") == "csv":
                data_files.setdefault(src, d.metadata.get("columns") or [])
            elif src not in docs:
                docs.append(src)
        tables = self.rag.get_csv_tables(conversation_id) or []
        return {"session": session, "docs": docs, "data_files": data_files if tables else {},
                "tables": tables}

    # ── planning ──────────────────────────────────────────────────────────────

    def plan(self, question: str, inv: Dict[str, Any]) -> Optional[List[dict]]:
        docs = "\n".join(f"- {d}" for d in inv["docs"]) or "- (none)"
        tables = "\n".join(f"- {f}: columns {', '.join(map(str, cols[:25]))}"
                           for f, cols in inv["data_files"].items()) or "- (none)"
        try:
            reply = self.plan_llm.invoke(PLAN_PROMPT.format(docs=docs, tables=tables, question=question)).content
        except Exception as e:
            logger.warning(f"⚠️  Planner failed: {e}")
            return None
        steps = validate_plan(parse_json(reply), bool(inv["docs"]), bool(inv["tables"]))
        for s in steps or []:
            if s["source"] == "documents":
                s["ask"] = strip_file_names(s["ask"], inv["docs"])
        if steps:
            logger.info("🧭  Plan: " + " | ".join(f"{s['id']}[{s['source']}] {s['ask']}" for s in steps))
        else:
            logger.info("🧭  Plan rejected or empty")
        return steps

    # ── document retrieval: every file gets a fair share ─────────────────────

    def retrieve(self, session: Dict[str, Any], query: str,
                 scorer: Optional[Callable[[List[Tuple[str, str]]], List[float]]] = None
                 ) -> Tuple[List[Any], List[str]]:
        """
        Returns (passages, files_searched). Passages carry metadata
        'rerank_score'. Candidates come from BM25 and FAISS over document
        chunks only, plus the best dense matches inside each file, so a file
        that the global top-k would miss still gets reranked.
        """
        from langchain_community.retrievers import BM25Retriever

        chunks = [d for d in session.get("documents", []) if d.metadata.get("source_type") != "csv"]
        files = list(dict.fromkeys(d.metadata.get("source", "?") for d in chunks))
        if not chunks:
            return [], files

        cands: Dict[str, Any] = {}

        def add(ds):
            for d in ds:
                if d.metadata.get("source_type") == "csv":
                    continue
                cands.setdefault(d.page_content[:200], d)

        try:
            bm = BM25Retriever.from_documents(chunks)
            bm.k = min(POOL_K, len(chunks))
            add(bm.invoke(query))
        except Exception as e:
            logger.warning(f"⚠️  BM25 failed: {e}")

        vs = session.get("vectorstore")
        if vs is not None:
            n = vs.index.ntotal
            try:
                add(vs.similarity_search(query, k=min(POOL_K, n), fetch_k=n,
                                         filter={"source_type": "document"}))
                for f in files:
                    add(vs.similarity_search(query, k=2, fetch_k=n, filter={"source": f}))
            except Exception as e:
                logger.warning(f"⚠️  Dense retrieval failed: {e}")

        pool = list(cands.values())
        if not pool:
            return [], files
        score = scorer or (lambda pairs: list(self.rag.cross_encoder.predict(pairs)))
        scores = score([(query, d.page_content) for d in pool])
        for d, s in zip(pool, scores):
            d.metadata["rerank_score"] = float(s)
        ranked = sorted(pool, key=lambda d: d.metadata["rerank_score"], reverse=True)

        # per-file top PER_DOC_K, then the best overall, capped at MAX_PASSAGES
        per_file: Dict[str, int] = {}
        picked = []
        for d in ranked:
            f = d.metadata.get("source", "?")
            if per_file.get(f, 0) < PER_DOC_K:
                per_file[f] = per_file.get(f, 0) + 1
                picked.append(d)
        # keep each file's best chunk, then fill by score
        best_each = {}
        for d in picked:
            best_each.setdefault(d.metadata.get("source", "?"), d)
        keep = list(best_each.values())
        for d in picked:
            if len(keep) >= MAX_PASSAGES:
                break
            if d not in keep:
                keep.append(d)
        keep.sort(key=lambda d: d.metadata["rerank_score"], reverse=True)
        return keep[:max(MAX_PASSAGES, len(best_each))], files

    # ── one documents step ───────────────────────────────────────────────────

    def documents_step(self, ask: str, session: Dict[str, Any]) -> Dict[str, Any]:
        passages, files = self.retrieve(session, ask)
        out = {"source": "documents", "searched": files, "evidence": [], "status": "not_found",
               "answer": "", "confidence": "low", "note": ""}
        if not passages:
            out["note"] = "No document text to search."
            return out
        corpus = " ".join(d.page_content for d in session.get("documents", [])
                          if d.metadata.get("source_type") != "csv")
        missing = unknown_names(ask, corpus)
        if missing:
            out["note"] = "None of the documents mention " + ", ".join(f"“{m}”" for m in missing) + "."
            logger.info(f"   🚫  premise not in any document: {missing}")
            return out

        def label(i, d):
            page = d.metadata.get("page")
            return f"[{i}] (file: {d.metadata.get('source', '?')}{f', page {page}' if page else ''})"

        text = "\n\n".join(f"{label(i + 1, d)}\n{d.page_content}" for i, d in enumerate(passages))
        try:
            reply = self.plan_llm.invoke(EXTRACT_PROMPT.format(ask=ask, passages=text)).content
        except Exception as e:
            out["note"] = f"Extraction failed: {e}"
            return out
        data = parse_json(reply) or {}

        claims = []
        for c in data.get("claims") or []:
            try:
                idx = int(c.get("passage")) - 1
            except (TypeError, ValueError):
                continue
            if not 0 <= idx < len(passages):
                continue
            d = passages[idx]
            quote = str(c.get("quote") or "").strip()
            value = str(c.get("value") or "").strip()
            if not quote_supported(quote, d.page_content) or not value_supported(value, d.page_content):
                logger.info(f"   ✂️  dropped unsupported claim: {quote[:80]!r} / {value[:40]!r}")
                continue
            claims.append({
                "source": d.metadata.get("source", "?"),
                "page": d.metadata.get("page"),
                "quote": quote,
                "value": value,
                "score": round(d.metadata.get("rerank_score", -99.0), 2),
            })

        out["note"] = str(data.get("note") or "")
        if not data.get("found") or not claims:
            out["evidence"] = claims
            if data.get("found") and not claims:
                out["note"] = "An answer was suggested but no passage supports it."
            return out

        out["evidence"] = claims
        out["answer"] = str(data.get("answer") or claims[0]["value"]).strip()
        if detect_conflict(claims, bool(data.get("conflict"))):
            out["status"] = "conflicting"
            out["confidence"] = "low"
            return out
        out["status"] = "found"
        best = max(c["score"] for c in claims)
        level = level_from_score(best)
        # corroboration: the same answer stated in two different files
        if len({c["source"] for c in claims}) >= 2 and level == "medium":
            level = "high"
        out["confidence"] = level
        return out

    # ── one data step ────────────────────────────────────────────────────────

    def data_step(self, ask: str, conversation_id: str, tables: List[str]) -> Dict[str, Any]:
        out = {"source": "data", "status": "not_found", "answer": "", "confidence": "low",
               "evidence": [], "note": "", "searched": []}
        try:
            res = self.sql.analyze(question=ask, allowed_tables=tables, conversation_id=conversation_id)
        except Exception as e:
            out["note"] = f"Query failed: {e}"
            return out
        rows = res.get("data") or []
        sql = res.get("sql_query") or ""
        out.update({"sql_query": sql, "rows": rows[:20], "row_count": res.get("row_count", len(rows)),
                    "searched": [t for t in tables if t in sql] or tables})
        note = (res.get("explanation") or res.get("answer") or "").strip()
        if not res.get("success") or not rows or not sql:
            out["note"] = note or "The data has nothing for this."
            return out
        skipped = ignored_values(ask, sql + " " + json.dumps(rows[:50], default=str), self.data_values(tables))
        if skipped:
            out["note"] = "The query couldn't apply " + ", ".join(f"“{v}”" for v in skipped) + " to this data."
            return out
        try:
            reply = self.plan_llm.invoke(DATA_CHECK_PROMPT.format(
                ask=ask, sql=sql, n=min(20, len(rows)), rows=json.dumps(rows[:20], default=str),
                note=note[:600])).content
            check = parse_json(reply) or {}
        except Exception as e:
            check = {"found": True, "answer": note[:120]}
            logger.warning(f"⚠️  Data check failed: {e}")
        if not check.get("found"):
            out["note"] = check.get("missing") or "The data can't answer this as asked."
            return out
        answer = str(check.get("answer") or "").strip()
        bad = unsupported_numbers(answer, json.dumps(rows[:50], default=str))
        if bad:
            out["note"] = f"Answer had numbers not in the result: {bad}"
            return out
        out.update({"status": "found", "answer": answer, "confidence": "high", "note": note[:300]})
        return out

    # ── run ───────────────────────────────────────────────────────────────────

    def run(self, question: str, conversation_id: str, steps: List[dict],
            inv: Dict[str, Any]) -> Dict[str, Any]:
        answers: Dict[str, str] = {}
        results: Dict[str, dict] = {}
        pending = list(steps)
        with ThreadPoolExecutor(max_workers=3) as pool:
            while pending:
                ready = [s for s in pending if all(u in results for u in s["uses"])]
                if not ready:          # can't happen after validate_plan; be safe
                    break
                futures = {}
                for s in ready:
                    blocked = [u for u in s["uses"] if results[u]["status"] not in ("found", "conflicting")]
                    if blocked:
                        results[s["id"]] = {**s, "status": "blocked", "answer": "", "confidence": "low",
                                            "evidence": [], "searched": [],
                                            "note": f"Needs {', '.join(blocked)}, which wasn't found."}
                        continue
                    used = {u: answers[u] for u in s["uses"] if u in answers}
                    bridged = []
                    if s["source"] == "data" and used:
                        values = self.data_values(inv["tables"])
                        for u, a in used.items():
                            v = match_data_value(a, values)
                            if v and v != a:
                                used[u] = v
                                bridged.append(f"“{a}” matched to the data value “{v}”")
                    asked = fill_placeholders(s["ask"], {**answers, **used}, s["uses"])
                    if bridged:
                        logger.info("   🔗  " + "; ".join(bridged))
                    if s["source"] == "documents":
                        fut = pool.submit(self.documents_step, asked, inv["session"])
                    else:
                        fut = pool.submit(self.data_step, asked, conversation_id, inv["tables"])
                    futures[s["id"]] = (s, asked, fut, bridged)
                for sid, (s, asked, fut, bridged) in futures.items():
                    r = fut.result()
                    if bridged:
                        r["note"] = ("; ".join(bridged) + ". " + r.get("note", "")).strip()
                    results[sid] = {**s, **r, "asked": asked}
                    if r["status"] in ("found", "conflicting") and r["answer"]:
                        answers[sid] = r["answer"]
                    logger.info(f"   {sid} [{s['source']}] {r['status']} ({r.get('confidence')}): "
                                f"{asked} → {r.get('answer', '')[:80]}")
                pending = [s for s in pending if s["id"] not in results]

        ordered = [results[s["id"]] for s in steps if s["id"] in results]
        return self._compose(question, ordered, inv)

    # ── final answer ─────────────────────────────────────────────────────────

    def _findings_text(self, steps: List[dict]) -> str:
        lines = []
        for s in steps:
            head = f"- Asked: {s.get('asked', s['ask'])}"
            if s["status"] == "found":
                lines.append(f"{head}\n  Answer: {s['answer']}")
            elif s["status"] == "conflicting":
                vals = "; ".join(f"{c['value']} (file {c['source']})" for c in s["evidence"])
                lines.append(f"{head}\n  Sources disagree: {vals}. {s.get('note', '')}")
            elif s["status"] == "blocked":
                lines.append(f"{head}\n  Could not be checked: an earlier fact it depends on was not found.")
            else:
                lines.append(f"{head}\n  Not found in the uploaded files. {s.get('note', '')}")
        return "\n".join(lines)

    def _evidence_text(self, steps: List[dict], question: str) -> str:
        parts = [question]
        for s in steps:
            parts.append(s.get("answer", ""))
            parts.extend(c.get("quote", "") + " " + c.get("value", "") for c in s.get("evidence", []))
            parts.append(json.dumps(s.get("rows", [])[:50], default=str))
        return "\n".join(parts)

    def _fallback_answer(self, steps: List[dict]) -> str:
        lines = []
        last = steps[-1]
        if last["status"] == "found":
            lines.append(f"**{last['answer']}**")
        for s in steps:
            if s["status"] == "conflicting":
                vals = "; ".join(f"{c['value']} ({c['source']})" for c in s["evidence"])
                lines.append(f"The files disagree on “{s.get('asked', s['ask'])}”: {vals}.")
            elif s["status"] in ("not_found", "blocked"):
                lines.append(f"Couldn't find: {s.get('asked', s['ask'])}")
            elif s is not last:
                lines.append(f"{s.get('asked', s['ask'])} → {s['answer']}")
        return "\n\n".join(lines)

    def _compose(self, question: str, steps: List[dict], inv: Dict[str, Any]) -> Dict[str, Any]:
        findings = self._findings_text(steps)
        any_answer = any(s["status"] in ("found", "conflicting") for s in steps)
        if not any_answer:
            answer = "This information is not available in the uploaded files."
            guard = "no step found anything"
        else:
            try:
                answer = self.write_llm.invoke(SYNTH_PROMPT.format(
                    question=question, findings=findings, language=self.answer_language(question))).content.strip()
            except Exception as e:
                logger.warning(f"⚠️  Synthesis failed: {e}")
                answer = ""
            bad = unsupported_numbers(answer, self._evidence_text(steps, question)) if answer else []
            guard = "ok"
            if not answer or bad:
                guard = f"rewritten: numbers not in evidence {bad}" if bad else "rewritten: synthesis failed"
                logger.info(f"🛡️  Final answer {guard}")
                answer = self._fallback_answer(steps)

        conf = chain_confidence(steps)
        table_file = self._table_files(inv)
        sources, seen = [], set()
        for s in steps:
            for c in s.get("evidence", []):
                key = (c["source"], c.get("page"))
                if key in seen:
                    continue
                seen.add(key)
                src = {"source": c["source"], "type": "document", "preview": c["quote"][:150],
                       "relevance_score": c.get("score")}
                if c.get("page"):
                    src["page"] = c["page"]
                sources.append(src)
            if s["source"] == "data" and s["status"] == "found":
                for t in s.get("searched", []):
                    f = table_file.get(t, t)
                    if (f, None) not in seen:
                        seen.add((f, None))
                        sources.append({"source": f, "type": "data", "preview": s.get("sql_query", "")[:150]})

        trace = [{
            "id": s["id"], "ask": s.get("asked", s["ask"]), "source": s["source"], "status": s["status"],
            "answer": s.get("answer", ""), "confidence": s.get("confidence", "low"),
            "note": s.get("note", ""),
            "evidence": [{k: c.get(k) for k in ("source", "page", "quote", "value", "score")}
                         for c in s.get("evidence", [])][:4],
            "searched": [table_file.get(f, f) for f in s.get("searched", [])],
            **({"sql_query": s.get("sql_query"), "rows": s.get("rows", [])[:5]} if s["source"] == "data" else {}),
        } for s in steps]

        result = {
            "success": True,
            "question": question,
            "answer": answer,
            "explanation": answer,
            "sources": sources,
            "routing": "investigation",
            "agent": "investigator",
            "routing_reason": f"Answered in {len(steps)} linked steps across documents and data",
            "investigation": {
                "steps": trace,
                "confidence": conf,
                "gaps": [s.get("asked", s["ask"]) for s in steps if s["status"] in ("not_found", "blocked")],
                "conflicts": [s.get("asked", s["ask"]) for s in steps if s["status"] == "conflicting"],
                "files": inv["docs"] + list(inv["data_files"].keys()),
                "answer_check": guard,
            },
        }
        # Show the last successful data step's table and SQL like a normal SQL answer
        for s in reversed(steps):
            if s["source"] == "data" and s["status"] == "found":
                result["sql_query"] = s.get("sql_query")
                result["data"] = s.get("rows", [])
                result["row_count"] = s.get("row_count")
                break
        return result

    @staticmethod
    def _table_files(inv: Dict[str, Any]) -> Dict[str, str]:
        """upload_<cid>_01_orders_messy -> 01_orders_messy.csv (best effort)."""
        out = {}
        for f in inv["data_files"]:
            stem = re.sub(r"[^a-z0-9]+", "_", f.rsplit(".", 1)[0].lower()).strip("_")
            for t in inv["tables"]:
                if stem and stem in t.lower():
                    out[t] = f
        return out
