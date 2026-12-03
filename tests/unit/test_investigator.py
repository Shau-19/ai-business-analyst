"""
The investigator's deterministic parts, with fake LLMs and fake embeddings:
plan validation, placeholder filling, quote checking, conflict rule, number
guard, confidence, per-file retrieval, and a full run end to end.
"""

import json

import pytest
from langchain.schema import Document

from agents.investigator import (
    Investigator, value_supported, chain_confidence, detect_conflict, fill_placeholders, parse_json,
    quote_supported, unsupported_numbers, validate_plan,
)


# ── parsing and plan validation ──────────────────────────────────────────────

def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('Sure!\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert parse_json("no json here") is None
    assert parse_json('{"broken": } then {"ok": 2}') == {"ok": 2}


def test_plan_renumbers_and_keeps_dependencies():
    raw = {"steps": [{"id": "a", "ask": "Which courier serves West?", "source": "document"},
                     {"id": "b", "ask": "Orders handled by {a}?", "source": "sql", "uses": ["a"]}]}
    steps = validate_plan(raw, has_docs=True, has_data=True)
    assert [s["id"] for s in steps] == ["s1", "s2"]
    assert steps[1]["source"] == "data" and steps[1]["uses"] == ["s1"]
    assert "{s1}" in steps[1]["ask"]


@pytest.mark.parametrize("raw", [
    None, {}, {"steps": []}, {"steps": "x"},
    {"steps": [{"ask": "", "source": "documents"}]},
    {"steps": [{"ask": "q", "source": "web"}]},
    {"steps": [{"id": "s1", "ask": "uses the future {s2}", "source": "documents"},
               {"id": "s2", "ask": "q", "source": "documents"}]},
])
def test_bad_plans_are_rejected(raw):
    assert validate_plan(raw, True, True) is None


def test_plan_cannot_use_a_source_the_session_lacks():
    raw = {"steps": [{"ask": "total orders", "source": "data"}]}
    assert validate_plan(raw, has_docs=True, has_data=False) is None


def test_plan_is_capped_at_four_steps():
    raw = {"steps": [{"ask": f"q{i}", "source": "documents"} for i in range(9)]}
    assert len(validate_plan(raw, True, False)) == 4


def test_fill_placeholders():
    assert fill_placeholders("Who manages {s1}?", {"s1": "BlueDart Express"}, ["s1"]) == "Who manages BlueDart Express?"
    # a dependency without a placeholder is appended, once
    assert fill_placeholders("Who manages it?", {"s1": "BlueDart"}, ["s1"]) == "Who manages it? (BlueDart)"
    assert fill_placeholders("Who manages BlueDart?", {"s1": "BlueDart"}, ["s1"]) == "Who manages BlueDart?"


# ── evidence checks ──────────────────────────────────────────────────────────

PASSAGE = "Decisions\nTerminate the SwiftShip Logistics contract for the West region on 31 December 2024.\n" \
          "Move West deliveries to BlueDart Express from 1 January 2025."


@pytest.mark.parametrize("quote, ok", [
    ("Move West deliveries to BlueDart Express from 1 January 2025", True),
    ("move west deliveries to  BlueDart Express", True),                   # case and spacing
    ("Move West deliveries — to BlueDart Express, from 1 January 2025.", True),  # punctuation
    ("Move West deliveries to BlueDart Express from 1 February 2025", False),  # one word swapped
    ("Move deliveries to DHL from March", False),                          # invented
    ("BlueDart", False),                                                   # too short to count
    ("", False),
])
def test_quote_supported(quote, ok):
    assert quote_supported(quote, PASSAGE) is ok


def test_value_numbers_must_be_in_the_passage():
    assert value_supported("1 January 2025", PASSAGE)
    assert value_supported("BlueDart Express", PASSAGE)
    assert not value_supported("2 January 2025", PASSAGE)
    assert not value_supported("31.5", "rating 31 and 5")


def test_spelled_numbers_count_as_their_digits():
    assert value_supported("12", "Twelve new support agents will be hired in Q4.")
    assert not value_supported("13", "Twelve new support agents will be hired in Q4.")


def test_file_names_are_taken_out_of_document_steps():
    from agents.investigator import strip_file_names
    files = ["05_Q3_2024_Business_Review.pdf", "06_Courier_Review_Meeting.docx"]
    assert strip_file_names("According to the 05_Q3_2024_Business_Review.pdf, which region has the lowest rating?",
                            files) == "Which region has the lowest rating?"
    assert strip_file_names("In the 06_Courier_Review_Meeting.docx, who signs the contract?", files) \
        == "Who signs the contract?"
    assert strip_file_names("Who signs the contract (06_Courier_Review_Meeting)?", files) == "Who signs the contract ?"
    assert strip_file_names("Who signs the contract?", files) == "Who signs the contract?"


def test_names_no_document_mentions_are_caught():
    from agents.investigator import unknown_names
    corpus = "Courier Review Meeting. Attendees: Priya Nair (Operations). SwiftShip Logistics handles West."
    assert unknown_names("What did the CEO say about SwiftShip in the courier review meeting?", corpus) == ["ceo"]
    assert unknown_names("What did Priya Nair decide about SwiftShip Logistics?", corpus) == []
    assert unknown_names("Which courier handles West deliveries?", corpus) == []    # sentence start ignored
    assert unknown_names("According to Operations, what changes in March?", corpus) == []


def test_sql_that_ignores_a_named_value_is_caught():
    from agents.investigator import ignored_values
    vals = ["West", "East", "Paid Social", "email"]
    q = "How much did the West region spend on Paid Social in August 2024?"
    # the national total: Paid Social is used, West is not
    assert ignored_values(q, "SELECT SUM(Spend) FROM m WHERE Channel = 'Paid Social' [{\"s\": 51788}]", vals) == ["West"]
    assert ignored_values(q, "SELECT SUM(Spend) FROM m WHERE Region='West' AND Channel='Paid Social'", vals) == []
    # a ranking query that returns West in its rows is fine
    assert ignored_values("Is West the lowest-rated region?",
                          "SELECT Region, AVG(r) FROM o GROUP BY Region [{\"Region\": \"West\"}]", vals) == []
    assert ignored_values("How many orders came by email?", "SELECT COUNT(*) FROM o", vals) == []   # lowercase value


def test_answer_language_is_named_explicitly():
    inv, _, _ = make_investigator([], {"documents": [], "vectorstore": None})
    assert inv.answer_language("From what date will BlueDart Express handle West deliveries?") == "English"


def test_bridged_fact_is_matched_to_the_data_spelling():
    from agents.investigator import match_data_value
    vals = ["West", "East", "Paid Social", "Social", "Support", "North"]
    assert match_data_value("West region", vals) == "West"
    assert match_data_value("the Paid Social channel", vals) == "Paid Social"   # longest wins
    assert match_data_value("Support team", vals) == "Support"
    assert match_data_value("BlueDart Express", vals) is None
    assert match_data_value("Northwest", vals) is None                          # whole words only


def test_unsupported_numbers():
    assert unsupported_numbers("West has **222** orders, rating 3.51", "rows: 222, 3.5089") == []
    assert unsupported_numbers("Revenue was $6.5M", "Q4 target $6.5M") == []
    assert unsupported_numbers("There were 245 orders", "rows: 222") == [245.0]
    assert unsupported_numbers("In 2024, 1 or 2 items", "") == []      # years and small counts ignored


def test_conflict_needs_two_values_from_two_files_and_the_llm_flag():
    a = {"value": "1 January 2025", "source": "meeting.docx"}
    b = {"value": "1 February 2025", "source": "update.txt"}
    assert detect_conflict([a, b], True)
    assert not detect_conflict([a, b], False)                     # LLM didn't say they conflict
    assert not detect_conflict([a, {**b, "source": "meeting.docx"}], True)   # same file
    assert not detect_conflict([a, {**a, "source": "update.txt"}], True)     # same value


def test_chain_confidence_is_the_weakest_step():
    f = lambda c: {"status": "found", "confidence": c}  # noqa: E731
    assert chain_confidence([f("high"), f("high")]) == "high"
    assert chain_confidence([f("high"), f("medium")]) == "medium"
    assert chain_confidence([f("high"), {"status": "not_found", "confidence": "high"}]) == "low"
    assert chain_confidence([]) == "low"


# ── retrieval and a full run with fakes ──────────────────────────────────────

class FakeLLM:
    """Replies by matching a key phrase in the prompt."""

    def __init__(self, replies):
        self.replies, self.prompts = replies, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        for key, reply in self.replies:
            if key in prompt:
                return type("R", (), {"content": reply if isinstance(reply, str) else json.dumps(reply)})()
        raise AssertionError(f"no fake reply for prompt: {prompt[:200]}")


def keyword_scorer(pairs):
    """Cross-encoder stand-in: shared words between query and passage."""
    out = []
    for q, p in pairs:
        qw = {w for w in q.lower().split() if len(w) > 3}
        out.append(float(sum(w in p.lower() for w in qw)) - 1.0)
    return out


@pytest.fixture
def session():
    from langchain_community.vectorstores import FAISS
    try:
        from langchain_core.embeddings import DeterministicFakeEmbedding
    except ImportError:                                    # older langchain-core
        from langchain_community.embeddings import DeterministicFakeEmbedding
    long_doc = [Document(page_content=f"Generic quarterly filler paragraph {i} about revenue and plans.",
                         metadata={"source": "big_report.pdf", "source_type": "document", "page": i})
                for i in range(30)]
    docs = long_doc + [
        Document(page_content=PASSAGE, metadata={"source": "meeting.docx", "source_type": "document"}),
        Document(page_content="Our account manager at BlueDart Express is Arjun Rao, based in Pune.",
                 metadata={"source": "update.txt", "source_type": "document"}),
        Document(page_content="Region: West | Units: 3", metadata={"source": "orders.csv", "source_type": "csv"}),
    ]
    vs = FAISS.from_documents(docs, DeterministicFakeEmbedding(size=32))
    return {"documents": docs, "vectorstore": vs}


def make_investigator(replies, session, tables=None, sql_result=None):
    rag = type("Rag", (), {})()
    rag.get_or_create_session = lambda cid: session
    rag.get_csv_tables = lambda cid: tables or []
    rag.cross_encoder = type("CE", (), {"predict": staticmethod(keyword_scorer)})()
    sql = type("Sql", (), {})()
    sql.calls = []

    def analyze(question, allowed_tables, conversation_id):
        sql.calls.append(question)
        return sql_result or {"success": True, "data": [], "row_count": 0}
    sql.analyze = analyze
    llm = FakeLLM(replies)
    return Investigator(rag, sql, plan_llm=llm, write_llm=llm), llm, sql


def test_every_file_gets_a_passage_even_when_one_file_dominates(session):
    inv, _, _ = make_investigator([], session)
    passages, files = inv.retrieve(session, "revenue plans account manager", scorer=keyword_scorer)
    sources = {p.metadata["source"] for p in passages}
    assert {"big_report.pdf", "meeting.docx", "update.txt"} <= sources
    assert "orders.csv" not in files                         # spreadsheets aren't searched as text


def test_full_run_bridges_a_fact_between_steps(session):
    replies = [
        ("Split the question", {"steps": [
            {"id": "s1", "ask": "Which courier takes over West deliveries?", "source": "documents"},
            {"id": "s2", "ask": "Who is the account manager at {s1}?", "source": "documents", "uses": ["s1"]}]}),
        ("Question: Which courier takes over West deliveries?", {
            "found": True, "answer": "BlueDart Express", "conflict": False,
            "claims": [{"passage": 1, "quote": "Move West deliveries to BlueDart Express", "value": "BlueDart Express"}]}),
        ("Question: Who is the account manager at BlueDart Express?", {
            "found": True, "answer": "Arjun Rao", "conflict": False,
            "claims": [{"passage": 1, "quote": "Our account manager at BlueDart Express is Arjun Rao",
                        "value": "Arjun Rao"}]}),
        ("Write the answer", "The account manager is **Arjun Rao**."),
    ]
    inv, llm, _ = make_investigator(replies, session)
    info = inv.inventory("c")
    steps = inv.plan("Who manages the account at the new West courier?", info)
    r = inv.run("Who manages the account at the new West courier?", "c", steps, info)
    assert r["routing"] == "investigation"
    assert "Arjun Rao" in r["answer"]
    trace = r["investigation"]["steps"]
    assert trace[1]["ask"] == "Who is the account manager at BlueDart Express?"   # bridged
    assert [s["status"] for s in trace] == ["found", "found"]
    assert {s["source"] for s in r["sources"]} == {"meeting.docx", "update.txt"}


def test_invented_quote_makes_the_step_not_found_and_blocks_the_next(session):
    replies = [
        ("Split the question", {"steps": [
            {"ask": "Which courier takes over West deliveries?", "source": "documents"},
            {"ask": "Who is the account manager at {s1}?", "source": "documents", "uses": ["s1"]}]}),
        ("Question: Which courier takes over", {
            "found": True, "answer": "DHL", "conflict": False,
            "claims": [{"passage": 1, "quote": "West deliveries move to DHL next spring", "value": "DHL"}]}),
    ]
    inv, _, _ = make_investigator(replies, session)
    info = inv.inventory("c")
    steps = inv.plan("q", info)
    r = inv.run("q", "c", steps, info)
    statuses = [s["status"] for s in r["investigation"]["steps"]]
    assert statuses == ["not_found", "blocked"]
    assert "not available" in r["answer"].lower()
    assert r["investigation"]["confidence"] == "low"


def test_conflict_is_reported_not_averaged(session):
    session["documents"].append(Document(page_content="BlueDart Express takes over West deliveries from 1 February 2025.",
                                         metadata={"source": "update.txt", "source_type": "document"}))
    replies = [
        ("Split the question", {"steps": [{"ask": "When does BlueDart Express take over West deliveries?",
                                           "source": "documents"}]}),
        ("Question: When does BlueDart", None),   # filled below with real passage numbers
        ("Write the answer", "The files disagree: **1 January 2025** (meeting.docx) or **1 February 2025** (update.txt)."),
    ]
    inv, llm, _ = make_investigator(replies, session)
    info = inv.inventory("c")
    passages, _ = inv.retrieve(session, "When does BlueDart Express take over West deliveries?", scorer=keyword_scorer)
    idx = {p.metadata["source"]: i + 1 for i, p in enumerate(passages) if "BlueDart" in p.page_content
           and ("January" in p.page_content or "February" in p.page_content)}
    llm.replies[1] = ("Question: When does BlueDart", {
        "found": True, "answer": "1 January or 1 February 2025", "conflict": True,
        "claims": [{"passage": idx["meeting.docx"], "quote": "Move West deliveries to BlueDart Express from 1 January 2025",
                    "value": "1 January 2025"},
                   {"passage": idx["update.txt"], "quote": "BlueDart Express takes over West deliveries from 1 February 2025",
                    "value": "1 February 2025"}]})
    steps = inv.plan("q", info)
    r = inv.run("When does BlueDart start in the West?", "c", steps, info)
    assert r["investigation"]["steps"][0]["status"] == "conflicting"
    assert r["investigation"]["conflicts"]
    assert "1 January" in r["answer"] and "1 February" in r["answer"]


def test_answer_with_a_number_no_step_produced_is_replaced(session):
    replies = [
        ("Split the question", {"steps": [
            {"ask": "Which region does SwiftShip serve?", "source": "documents"},
            {"ask": "How many orders came from {s1}?", "source": "data", "uses": ["s1"]}]}),
        ("Question: Which region does SwiftShip serve?", {
            "found": True, "answer": "West", "conflict": False,
            "claims": [{"passage": 1, "quote": "Terminate the SwiftShip Logistics contract for the West region",
                        "value": "West"}]}),
        ("A data question was answered", {"found": True, "answer": "222 orders"}),
        ("Write the answer", "The West region placed **245** orders."),     # wrong number
    ]
    sql_result = {"success": True, "sql_query": "SELECT COUNT(*) FROM upload_x_orders WHERE Region='West'",
                  "data": [{"COUNT(*)": 222}], "row_count": 1, "explanation": "222 orders"}
    inv, _, sql = make_investigator(replies, session, tables=["upload_x_orders"], sql_result=sql_result)
    info = inv.inventory("c")
    steps = inv.plan("q", info)
    r = inv.run("How many orders came from the SwiftShip region?", "c", steps, info)
    assert sql.calls == ["How many orders came from West?"]
    assert "245" not in r["answer"] and "222" in r["answer"]
    assert r["investigation"]["answer_check"].startswith("rewritten")
    assert r["sql_query"] and r["data"] == [{"COUNT(*)": 222}]


def test_data_step_rejects_an_answer_that_ignores_a_condition(session):
    replies = [
        ("Split the question", {"steps": [{"ask": "West spend on Paid Social in August 2024", "source": "data"},
                                          {"ask": "Who approved {s1}?", "source": "documents", "uses": ["s1"]}]}),
        ("A data question was answered", {"found": False, "answer": "", "missing": "the marketing data has no region"}),
    ]
    sql_result = {"success": True, "sql_query": "SELECT SUM(Spend) FROM upload_x_marketing WHERE Channel='Paid Social'",
                  "data": [{"SUM(Spend)": 51788.32}], "row_count": 1, "explanation": "51,788"}
    inv, _, _ = make_investigator(replies, session, tables=["upload_x_marketing"], sql_result=sql_result)
    info = inv.inventory("c")
    r = inv.run("q", "c", inv.plan("q", info), info)
    s1 = r["investigation"]["steps"][0]
    assert s1["status"] == "not_found" and "no region" in s1["note"]
    assert "51" not in r["answer"]
