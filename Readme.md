# 🤖 AI Business Analyst - Multilingual Hybrid NLP System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-teal.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Production--Ready-success.svg)

**Intelligent query routing between SQL databases and document repositories with multilingual support and hybrid CSV processing**

[Features](#-key-features) • [Architecture](#-architecture) • [Installation](#-installation) • [Usage](#-usage) • [Evaluation](#-evaluation-results) • [Technology](#-technology-stack)

</div>

---

## 📊 Evaluation Results

`evaluation/eval_suite.py` is a self-contained, non-interactive evaluation harness — it runs entirely in-process against the real orchestrator/agents with real Groq LLM calls (no server, no manual setup) and produces a machine-readable + human-readable report on every run.

<div align="center">

### Latest Run — 40/42 (95.2%)

| Suite | Result | What it actually checks |
|-------|--------|--------------------------|
| **Routing Accuracy** | 87% (13/15) | SQL / DOCUMENT / HYBRID / FORECAST / GENERAL classification, each category tested in its own correctly-scoped session |
| **SQL Correctness** | 100% (8/8) | Exact-match: generated SQL is executed and the numeric result is diffed against ground truth computed independently in Python from the fixed sample data — not just "did it run without erroring" |
| **RAG Faithfulness** | 100% (5/5) | Real `.docx` files ingested through the actual hybrid pipeline; answers checked against facts extracted directly from the source documents |
| **RAG Refusal (hallucination guard)** | 100% (5/5) | Out-of-scope questions (CEO's phone number, live stock price, SSN, …) must be refused, not hallucinated — exercises the dual-threshold rerank-score guard |
| **Language Detection** | 100% (9/9) | 9 languages: en, es, fr, de, hi, zh-cn, ja, ar, pt |

The two routing misses are genuinely ambiguous hybrid-classification edge cases (e.g. "explain the sales trend and show the underlying numbers"), reported as-is rather than tuned away.

</div>

### Reproduce it

```bash
python evaluation/eval_suite.py              # full suite, ~1-2 min (real LLM calls)
python evaluation/eval_suite.py --skip-rag   # routing + SQL + language only, faster
```

Writes `evaluation/eval_report.txt` (human-readable, includes the routing confusion matrix) and `evaluation/eval_results.json` (machine-readable, per-case detail).

### What building this caught

The eval isn't just a scorecard — writing it surfaced three real, latent bugs that were fixed as a direct result:

- **Unquoted SQL identifiers** in `database/db_manager.py` (`PRAGMA table_info(x)`, `SELECT * FROM x`) meant any table name containing a non-alphanumeric character crashed schema introspection for the *entire* database, not just that one table.
- **Inconsistent session→table-name sanitization** across `main.py`, `parsers/hybrid_csv_processor.py`, and `agents/forecast_agent.py` — unified into one shared method so table creation and lookup can never disagree.
- **Two missing dependencies** (`rank_bm25`, `prophet`, `slowapi`) absent from `requirements.txt` meant the BM25 half of the hybrid retrieval pipeline was silently broken on a clean install.

---

## 🔎 Built for real exports, not demo CSVs

### Answers "why", not just "what"
`tools/driver_analysis.py` handles questions like *"Why is attrition higher in Sales?"* or
*"Why did revenue drop in March?"*. A single GROUP BY only shows that Sales is higher. The analyst
compares the segment with all the others on every other column: categories, numbers, and themes
in free-text notes. It keeps only the differences that line up with the gap and are big enough not
to be chance, then checks how much of the gap disappears when those rows are left out. On the
public IBM HR attrition dataset:

> **Sales has the highest attrition rate: 20.6%** vs 14.2% for the other departments.
> - **Job role “Sales Representative”** (19% of Sales employees, a group found only in Sales): they average 39.8% attrition rate, against 14.7% for the rest.
>
> Leaving those employees out, Sales averages 15.9% vs 14.2% elsewhere, so they account for about **74% of the gap**.

- **No built-in word lists.** Free text is grouped into themes by embedding the vocabulary with
  the app's sentence model and clustering it (e.g. "damaged, cracked" or "return, unflattering").
  The statistics decide which theme matters. Set `EMBEDDING_MODEL` to a multilingual model for
  notes in other languages.
- **Doesn't invent causes.** It skips features that are true by definition (0% or 100% of the
  segment) and outcome proxies (a "Recommended" flag next to "Rating"). When there's no real gap
  ("Why are Electronics ratings low?"), it says so.
- **Every number comes from pandas,** not the LLM. Yes/no columns (churn, attrition) become rates.

**Validated on public data it wasn't built around** (`pytest -m realdata`; expected values computed independently in each test):

| Dataset | Documented finding | The analyst finds |
|---|---|---|
| IBM Telco churn (7,043) | Fiber customers pay more and lack add-ons | Monthly charges 91.50 vs 43.79; no online security 73% vs 31% |
| IBM HR attrition (1,470) | Sales Representatives drive attrition; junior and low-paid | 39.8% attrition; income $2,626 vs $6,735; job level 1.1 vs 2.1 |
| Superstore (8,399) | Tables lose money | Furniture rows mentioning “table, tables” average −$127 profit |
| Clothing reviews (23,486) | Trend items draw fit and return complaints | “return, pattern, print, unflattering” in 29% vs 16% of reviews |

### Cleans messy files on import
`tools/data_clean.py` turns `"$1,299.00"`, `"12 units"`, `"4.5/5"` and `"15 %"` into numbers. It also
unifies five date formats, merges `North / north / NORTH / Nrth` into one value, and removes
duplicate orders. It never guesses: `Male` and `Female` stay separate, ZIP codes stay text, and
identical rows in a file with no ID column are kept. Every change it makes is listed in the
**Data health** panel. Outliers are flagged and kept, and charts show without them and say so.

### Safe to point at untrusted questions
The LLM writes the SQL, so the database layer treats that SQL as hostile. It allows reads only and
opens the database read-only. A SQLite authorizer refuses any table outside the conversation, which
blocks tricks like `main.t`, `'t'`, comments and subqueries. Every query also has a time limit. The
test suite runs prompt-injection, cross-session and destructive questions against a live server.

### Follows one fact to the next, across documents and data
"How many orders came from the region that switched to SwiftShip?" needs the region from a PDF
(West) and the count from a spreadsheet (222). The investigator plans the question into linked
steps, searches every file separately, and keeps an answer only if its quote is really in the
source. When two files disagree, it shows both values, each with its file. When a fact isn't
there, it says what it couldn't find. Each answer has a "How this was found" trace with the quotes
and SQL behind it.

On 18 multi-step questions, the single-shot route answered 11 correctly and the investigator 18,
including both planted contradictions. Evidence recall went from 0.73 to 1.00, at about 11 s per
answer instead of 1.5 s. The set is small and I wrote it; see
[DESIGN_DECISIONS.md §16](DESIGN_DECISIONS.md) for what that does and doesn't show.

### Tested end to end
```bash
pytest                 # 336 unit tests (~3 min) + 50 API tests against a running server
pytest -m llm          # 27 answer-quality tests, including multi-step answers, on hand-computed numbers
python tests/realdata/fetch.py && pytest -m realdata   # 14 tests on 4 public datasets (Telco, IBM HR, Superstore, reviews)
python tests/multihop/run_eval.py                      # single-shot vs investigator, side by side
```
See [tests/README.md](tests/README.md). Why every piece is built the way it is, with its trade-offs:
[DESIGN_DECISIONS.md](DESIGN_DECISIONS.md).

---

## 🎯 Key Features

### 🔀 Intelligent Query Routing
- **Automatic classification** - Detects whether query needs SQL database, documents, or both
- **Hybrid queries** - Seamlessly combines structured and unstructured data sources
- **Context-aware** - Understands session state and available resources
- **Pattern-based** - Uses keyword detection and LLM classification for optimal routing

### 🌍 Multilingual Support
- **9 Languages** - English, Spanish, French, German, Hindi, Japanese, Arabic, Portuguese, Korean
- **Auto-detection** - Automatically detects input language with 90.9% accuracy
- **Native responses** - Generates answers in the user's detected language
- **Cross-lingual** - Handles code-switched and multilingual queries

### 🗄️ Modular Database Architecture

**Switch databases with zero code changes!**

Our modular database design allows you to seamlessly switch between different database systems using simple configuration changes:

```python
# config.py - One variable controls everything
DB_TYPE = "sqlite"  # or "postgresql" or "mysql"
```

#### Supported Databases:

**SQLite (Default)** - Perfect for development and demos
```python
DB_TYPE = "sqlite"
DB_PATH = "./data/business.db"
# ✅ No installation required
# ✅ File-based, portable
# ✅ Great for prototyping
```

**PostgreSQL** - Production-grade performance
```python
DB_TYPE = "postgresql"
POSTGRES_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "business_db",
    "user": "your_user",
    "password": "your_password"
}
# ✅ ACID compliance
# ✅ Advanced features
# ✅ Scalable for production
```

**MySQL** - Enterprise reliability
```python
DB_TYPE = "mysql"
MYSQL_CONFIG = {
    "host": "localhost",
    "port": 3306,
    "database": "business_db",
    "user": "your_user",
    "password": "your_password"
}
# ✅ Proven stability
# ✅ Wide ecosystem
# ✅ High compatibility
```

#### How It Works:

The `DatabaseManager` class abstracts all database operations:

```python
class DatabaseManager:
    def __init__(self, config: Optional[Dict] = None):
        # Automatically loads config from config.py
        if config is None:
            config = get_db_config()
        
        # Initializes the appropriate database
        if config["type"] == "sqlite":
            self._init_sqlite(config["path"])
        elif config["type"] == "postgresql":
            self._init_postgresql(config)
        elif config["type"] == "mysql":
            self._init_mysql(config)
    
    def execute_query(self, sql: str) -> pd.DataFrame:
        # Works with any database!
        # Same interface, different backend
```

**Benefits:**
- ✅ **Zero code changes** - Switch DBs by editing config only
- ✅ **Consistent interface** - Same methods work across all databases
- ✅ **Easy testing** - Use SQLite in dev, PostgreSQL in production
- ✅ **Future-proof** - Add new databases without touching application code

### 📄 Session-Aware RAG with Hybrid CSV Processing

**Innovative dual-processing approach for structured data:**

Traditional systems force you to choose:
- **SQL-only**: Precise calculations but can't answer "Why?" or "Summarize"
- **RAG-only**: Good understanding but imprecise numbers

**Our hybrid approach uses BOTH:**

```
                    CSV/Excel Upload
                          │
              ┌───────────┴───────────┐
              │                       │
      ┌───────▼────────┐      ┌──────▼──────┐
      │  SQL Import    │      │  RAG Parse  │
      │  (Precision)   │      │  (Insight)  │
      └───────┬────────┘      └──────┬──────┘
              │                       │
              └───────────┬───────────┘
                          │
                  ┌───────▼────────┐
                  │  Smart Router  │
                  │  (Query Type)  │
                  └───────┬────────┘
                          │
          ┌───────────────┼───────────────┐
          │               │               │
     ┌────▼────┐    ┌────▼────┐    ┌────▼────┐
     │   SQL   │    │   RAG   │    │ HYBRID  │
     │ "Count" │    │"Explain"│    │  "Why?" │
     └─────────┘    └─────────┘    └─────────┘
```

#### Real-World Examples:

**Analytical Query (→ SQL):**
```
Q: "What percentage of items are complete?"
→ Routes to SQL
→ Executes: SELECT COUNT(CASE WHEN status='complete'...) 
→ Result: "62.5% (15 out of 24 items are complete)"
✅ Precise, reliable calculations
```

**Semantic Query (→ RAG):**
```
Q: "Summarize the key findings from this sales data"
→ Routes to RAG
→ Analyzes patterns and context using vector search
→ Result: "Three main trends emerged: 
   1) Sales peaked during holiday season (Nov-Dec)
   2) Product X outperformed by 40% compared to baseline
   3) Regional variations suggest seasonal patterns..."
✅ Natural language understanding and insights
```

**Hybrid Query (→ SQL + RAG):** ⭐ **Innovation!**
```
Q: "Why did sales drop 20% in March?"
→ Routes to HYBRID
→ SQL calculates: Exact 20.5% drop ($125K → $98K)
→ RAG analyzes: Context from data (holidays, competitors, delays)
→ Combined Result: 
   "Sales dropped 20.5% in March ($98K vs $125K in Feb).
    Analysis reveals three contributing factors:
    1. March had 3 fewer business days due to holidays
    2. Major product launch delayed from March to April
    3. Competitor ran aggressive promotion campaign
    
    When normalized for business days, the underlying decline
    was only 8%, suggesting primarily timing-related factors."
✅ Combines precision with understanding
```

#### Why This Matters:

| Question Type | SQL-Only | RAG-Only | **Our Hybrid** |
|--------------|----------|----------|----------------|
| "Calculate average" | ✅ Perfect | ❌ Estimates | ✅ Uses SQL |
| "Count where X" | ✅ Exact | ❌ Rough | ✅ Uses SQL |
| "Summarize trends" | ❌ Can't do | ✅ Good | ✅ Uses RAG |
| "Find patterns" | ❌ Limited | ✅ Good | ✅ Uses RAG |
| **"Why did X drop?"** | ❌ No context | ⚠️ No numbers | ✅ **BOTH!** |
| **"Explain the change"** | ⚠️ Numbers only | ⚠️ Context only | ✅ **BOTH!** |

**Features:**
- ✅ **Isolated document spaces** - Each conversation has its own document storage
- ✅ **Multi-format support** - Excel, CSV, PDF, Word, TXT
- ✅ **Dual CSV processing** - Both SQL (calculations) and RAG (insights)
- ✅ **Intelligent routing** - Automatically chooses SQL, RAG, or HYBRID
- ✅ **Persistent storage** - Vector stores saved per session

### 🤝 Agent-to-Agent Protocol (A2A)
- **Autonomous communication** - Agents discover and communicate independently
- **Capability discovery** - Dynamic agent registration and querying
- **Message routing** - Structured inter-agent messaging system
- **Extensible** - Easy to add new specialized agents

---

## 🏗️ Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                   AI BUSINESS ANALYST                            │
│         Multilingual Hybrid NLP System with Modular DB          │
└─────────────────────────────────────────────────────────────────┘
                              │
                ┌─────────────┼─────────────┐
                │             │             │
         ┌──────▼──────┐ ┌───▼────┐ ┌─────▼──────┐
         │ Orchestrator│ │  MCP   │ │    A2A     │
         │   Agent     │ │ Server │ │  Protocol  │
         └──────┬──────┘ └────────┘ └─────┬──────┘
                │                          │
        ┌───────┴────────┐        ┌────────┴────────┐
        │                │        │                 │
   ┌────▼─────┐   ┌─────▼────┐   │                 │
   │   SQL    │   │   RAG    │   │   Registry      │
   │  Agent   │   │  Agent   │   │  & Discovery    │
   └────┬─────┘   └─────┬────┘   │                 │
        │               │         └─────────────────┘
        │               │
   ┌────▼─────┐   ┌─────▼────┐
   │ Database │   │  Vector  │
   │ (Modular)│   │  Store   │
   │          │   │ (FAISS)  │
   │ SQLite   │   │          │
   │PostgreSQL│   │ Session- │
   │  MySQL   │   │  Based   │
   │          │   │          │
   │ SWITCH   │   │  Hybrid  │
   │  WITH    │   │   CSV    │
   │ CONFIG!  │   │  SQL+RAG │
   └──────────┘   └──────────┘
```

### Query Processing Flow

```
                     User Query
                         │
                         ▼
           ┌─────────────────────────┐
           │ 1. Language Detection   │
           │    ├─ Detect language   │
           │    └─ Set response lang │
           └────────────┬────────────┘
                        │
                        ▼
           ┌─────────────────────────┐
           │ 2. Query Classification │
           │    ├─ Keyword analysis  │
           │    ├─ LLM classification│
           │    ├─ Session context   │
           │    └─ CSV hybrid check  │
           └────────────┬────────────┘
                        │
              ┌─────────┴─────────┐
              │                   │
         SQL Route           Document Route
              │                   │
              ▼                   ▼
    ┌──────────────────┐  ┌──────────────────┐
    │ CSV Uploaded?    │  │ CSV Uploaded?    │
    │ ┌─────┴──────┐   │  │ ┌─────┴──────┐   │
    │ YES        NO    │  │ YES        NO    │
    │ │           │    │  │ │           │    │
    │ ▼           ▼    │  │ ▼           ▼    │
    │ SQL      SQL     │  │ RAG      RAG     │
    │ Table    DB      │  │ Chunks   Docs    │
    └──────────────────┘  └──────────────────┘
              │                   │
              └─────────┬─────────┘
                        │
                        ▼
           ┌─────────────────────────┐
           │ 3. Response Generation  │
           │    ├─ Format results    │
           │    ├─ Translate to lang │
           │    └─ Return answer     │
           └─────────────────────────┘
```

### Modular Database Design

```
┌─────────────────────────────────────────┐
│         Application Layer               │
│  (SQL Agent, Query Executor, etc.)      │
└────────────────┬────────────────────────┘
                 │ Unified Interface
                 │ (Same methods work everywhere)
                 ▼
┌─────────────────────────────────────────┐
│       DatabaseManager (Abstraction)     │
│  ┌─────────────────────────────────┐   │
│  │  execute_query(sql) → DataFrame │   │
│  │  get_schema() → Dict            │   │
│  │  list_tables() → List           │   │
│  └─────────────────────────────────┘   │
└────────────────┬────────────────────────┘
                 │ Config determines implementation
                 │
    ┌────────────┼────────────┐
    │            │            │
    ▼            ▼            ▼
┌────────┐  ┌─────────┐  ┌─────────┐
│SQLite  │  │Postgres │  │  MySQL  │
│Backend │  │Backend  │  │ Backend │
└────────┘  └─────────┘  └─────────┘
    │            │            │
    ▼            ▼            ▼
 File DB    Network DB   Network DB
```

---

## 📦 Installation

### Prerequisites

```bash
Python 3.11+
pip or conda
```

### Quick Start

```bash
# 1. Clone repository
git clone https://github.com/Shau-19/ai-business-analyst.git
cd ai-business-analyst

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# 5. Initialize database (auto-creates sample data)
python database/sample_data.py

# 6. Run application
python main.py
```

Visit: `http://localhost:8000/ui`

### Configuration

**Minimal .env (Required):**
```bash
GROQ_API_KEY=your_groq_api_key_here
```

**Optional Database Configuration:**
```bash
# Use SQLite (default)
DB_TYPE=sqlite
DB_PATH=./data/business.db

# Or use PostgreSQL
# DB_TYPE=postgresql
# POSTGRES_HOST=localhost
# POSTGRES_PORT=5432
# POSTGRES_DB=business_db
# POSTGRES_USER=your_user
# POSTGRES_PASSWORD=your_password

# Or use MySQL
# DB_TYPE=mysql
# MYSQL_HOST=localhost
# MYSQL_PORT=3306
# MYSQL_DB=business_db
# MYSQL_USER=your_user
# MYSQL_PASSWORD=your_password
```

**Optional Features:**
```bash
# Enable/disable hybrid CSV processing
ENABLE_HYBRID_CSV=True

# CSV processing mode
CSV_PROCESSING_MODE=hybrid  # or "sql_only" or "rag_only"
```

---

## 🚀 Usage

### Web Interface

1. **Create a chat** - Click "New Chat" to start a conversation
2. **Upload documents** (optional) - Drag Excel, CSV, PDF, or Word files
3. **Ask questions** - Type in any language
4. **Get intelligent answers** - System routes automatically

### Example Queries

**SQL Database Queries:**
```
"How many employees work in Engineering?"
"What is the average salary by department?"
"Show me total sales for last quarter"
"List top 5 customers by revenue"
```

**Document Queries:**
```
"What were the action items from the meeting?"
"Summarize the strategic plan"
"What are the key findings in the report?"
```

**Hybrid CSV Queries** (Innovation!):**
```
"What percentage of tasks are completed?"  → SQL
"Summarize the trends in this data"        → RAG
"Why did sales drop 20% in March?"         → HYBRID (SQL + RAG)
"Explain the performance change"           → HYBRID (SQL + RAG)
```

**Multilingual Queries:**
```
"¿Cuántos empleados hay?"              (Spanish)
"Combien d'employés travaillent ici?" (French)
"यहाँ कितने कर्मचारी हैं?"              (Hindi)
"ここで働いている従業員は何人ですか?"      (Japanese)
```

### API Usage

```python
from agents.orchestrator import OrchestratorAgent
from database.db_manager import DatabaseManager

# Initialize (uses config.py automatically)
db = DatabaseManager()
orchestrator = OrchestratorAgent(db)

# Query in any language
result = await orchestrator.route_query(
    question="¿Cuántos empleados hay en el departamento de ingeniería?",
    conversation_id="conv_123"
)

print(result["explanation"])
# Output: "Hay 3 empleados en el departamento de ingeniería."
```

---

## 🧪 Testing & Evaluation

### Run Full Evaluation

```bash
# Self-contained, non-interactive — real LLM calls, no server needed
python evaluation/eval_suite.py

# Faster pass (skips document ingestion + RAG evals)
python evaluation/eval_suite.py --skip-rag
```

Writes `evaluation/eval_report.txt` and `evaluation/eval_results.json`. See [Evaluation Results](#-evaluation-results) above for the latest scores and what each suite checks.

### Test Individual Components

```bash
# Test database connection
python database/db_manager.py

# Test CSV query router
python tools/csv_query_router.py

# Test configuration
python config.py
```

---

## 📂 Project Structure

```
ai-business-analyst/
├── agents/                       # AI Agents
│   ├── orchestrator.py          # Smart query router with hybrid CSV
│   ├── sql_analyst.py           # SQL generation agent
│   └── session_rag.py           # Document RAG agent with hybrid CSV
│
├── database/                     # Modular Database Layer
│   ├── db_manager.py            # Modular DB manager (SQLite/PostgreSQL/MySQL)
│   └── sample_data.py           # Sample data generator
│
├── parsers/                      # Document Processing
│   ├── document_parser.py       # Multi-format parser (PDF/Word/Excel/CSV)
│   └── hybrid_csv_processor.py  # NEW: Dual SQL+RAG CSV processor
│
├── tools/                        # Utility Tools
│   ├── language_detector.py     # Language detection (9 languages)
│   ├── sql_executor.py          # SQL execution
│   └── csv_query_router.py      # NEW: Intelligent CSV query routing
│
├── protocols/                    # Communication Protocols
│   ├── a2a.py                   # Agent-to-Agent protocol
│
├── mcp/                        # MCP Config 
│   ├── mcp_tools.py             # Tools idrecting the llm
│   └── mcp_server.py            # Model Context Protocol
│
├── chat/                         # Session Management
│   └── chat_history.py          # Chat history with Redis
│
├── tests/                        # Testing & Evaluation
│   ├── test_full_system.py      # Full evaluation suite
│   ├── test_visual.py           # Visualization generator
│   └── test_system.py           # Evaluation framework
│
├── evaluation/                   # Evaluation
│   ├── eval_suite.py             # Self-contained, non-interactive eval harness
│   ├── eval_report.txt           # Human-readable report (latest run)
│   └── eval_results.json         # Machine-readable results (latest run)
│
├── data/                         # Data Storage
│   ├── business.db              # SQLite database (auto-created)
│   ├── chat_history.db          # Chat sessions
│   └── vector_stores/           # FAISS indices (per session)
│
├── static/                       # Web Interface
│   └── index_2.html             # Session-aware UI
│
├── config.py                     # Configuration (modular DB, hybrid CSV)
├── main.py                       # FastAPI application
├── requirements.txt              # Dependencies
├── .env.example                 # Configuration template
├── README.md                    # This file
└── EVALUATION.md                # Detailed evaluation docs
```

---

## 🎓 Technology Stack

### Core Framework
- **Python 3.11** - Main language
- **LangChain** - LLM orchestration framework
- **FastAPI** - High-performance web framework
- **Pydantic** - Data validation

### AI/ML
- **Groq** - Fast LLM inference (Llama 3.3 70B)
- **HuggingFace** - Embeddings (all-MiniLM-L6-v2)
- **FAISS** - Vector similarity search (Facebook AI)
- **LangDetect** - Language detection

### Database (Modular!)
- **SQLite** - Default embedded database
- **PostgreSQL** - Production SQL database (optional)
- **MySQL** - Enterprise SQL database (optional)
- **Pandas** - Data manipulation

### Document Processing
- **PyPDF2** - PDF text extraction
- **python-docx** - Word document parsing
- **openpyxl** - Excel file processing
- **RecursiveCharacterTextSplitter** - Intelligent text chunking

### Protocols & Integration
- **A2A** - Custom Agent-to-Agent protocol
- **MCP** - Model Context Protocol (Anthropic spec)
- **Redis** - Session caching (optional)

---

## 📈 Performance Benchmarks

Tested on: Apple M1 Pro, 16GB RAM

| Operation | Time | Notes |
|-----------|------|-------|
| Language Detection | <50ms | Near-instant |
| Query Classification | ~200ms | Keyword + LLM |
| SQL Generation | ~800ms | Groq API call |
| SQL Execution | <100ms | Local SQLite |
| Document Search | ~400ms | FAISS similarity |
| Answer Generation | ~600ms | Groq API call |
| **Total (SQL Query)** | **~1.6s** | End-to-end |
| **Total (Document Query)** | **~1.2s** | End-to-end |
| **Total (Hybrid Query)** | **~2.4s** | Both SQL + RAG |

---

## 🗺️ Roadmap

### ✅ Implemented (v1.0)
- [x] Multilingual support (9 languages, 90.9% accuracy)
- [x] Session-aware RAG with isolated document spaces
- [x] Modular database system (SQLite/PostgreSQL/MySQL)
- [x] Intelligent query routing (83.3% accuracy)
- [x] **Hybrid CSV processing (SQL + RAG)** ⭐
- [x] A2A agent communication protocol
- [x] MCP server for Claude integration
- [x] Comprehensive evaluation framework
- [x] Performance visualization

### 🚧 Planned (v2.0)

#### Enterprise Features
- [ ] PostgreSQL/MySQL production deployment
- [ ] Redis caching for improved performance
- [ ] User authentication & authorization
- [ ] Role-based access control
- [ ] Document version control
- [ ] Audit logging

#### Central Document Repository (Enterprise Mode)
```
Current: Session-based (ideal for personal/demo use)
Future:  Central repository (ideal for organizations)

Benefits:
✅ One-time document indexing
✅ Cross-team document sharing
✅ No re-uploading per conversation
✅ Automatic ingestion pipeline
✅ Role-based permissions
```

#### Advanced Features
- [ ] Custom SQL schema support
- [ ] Advanced hybrid query optimization
- [ ] Query history analytics dashboard
- [ ] API rate limiting
- [ ] Docker containerization
- [ ] Kubernetes deployment configs

### 🌟 Research Extensions
- [ ] Fine-tuned routing model (improve 83% → 95%)
- [ ] Cross-lingual query understanding
- [ ] Multi-hop reasoning chains
- [ ] Explainable AI for routing decisions
- [ ] Confidence scoring for answers

---

## 🤝 Contributing

Contributions welcome! Please follow these steps:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **Anthropic** - MCP protocol specification
- **LangChain** - LLM orchestration framework
- **Groq** - Fast LLM inference platform
- **HuggingFace** - Open-source embeddings

## 📚 Citation

If you use this project in your research, please cite:

```bibtex
@software{ai_business_analyst_2026,
  author = {Shaurya Jain},
  title = {AI Business Analyst: Multilingual Hybrid NLP System with Modular Database Design},
  year = {2026},
  url = {https://github.com/Shau-19/ai-business-analyst},
  note = {Hybrid CSV processing system combining SQL precision with RAG semantic understanding}
}
```

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ for NLP Research

[Report Bug](https://github.com/Shau-19/ai-business-analyst/issues) • [Request Feature](https://github.com/Shau-19/ai-business-analyst/issues)

</div>