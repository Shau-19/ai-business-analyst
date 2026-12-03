"""
Multi-step investigation through the live server (pytest -m llm).

One conversation holds the manual test pack plus a later logistics update
that contradicts the meeting notes. The full side-by-side measurement lives in
tests/multihop/run_eval.py; these check the HTTP path end to end.
"""

import json
import re
from pathlib import Path

import pytest

from conftest import BASE, ROOT, ask

pytestmark = pytest.mark.llm

PACK = ROOT / "tests" / "manual" / "pack"
FILES = [PACK / "01_orders_messy.csv", PACK / "05_Q3_2024_Business_Review.pdf",
         PACK / "06_Courier_Review_Meeting.docx", ROOT / "tests" / "multihop" / "08_Logistics_Update_Dec2024.txt"]


@pytest.fixture(scope="module")
def cid(convs):
    c = convs.new("pytest multihop")
    st = convs.upload(c, FILES)
    assert st["status"] == "ready", st
    return c


def test_document_fact_feeds_a_data_query(http, cid):
    r = ask(http, cid, "How many orders in the order data came from the region that switched to SwiftShip Logistics in June 2024?")
    assert r["routing"] == "investigation"
    assert re.search(r"\b222\b", r["answer"]), r["answer"]
    steps = r["investigation"]["steps"]
    assert [s["source"] for s in steps][:2] == ["documents", "data"]
    assert "West" in steps[1]["ask"] and steps[1]["sql_query"]
    assert {s["source"] for s in r["sources"]} >= {"01_orders_messy.csv"}


def test_files_that_disagree_are_both_reported(http, cid):
    r = ask(http, cid, "From what date will BlueDart Express handle West region deliveries?")
    a = r["answer"]
    assert re.search(r"1\s*jan", a, re.I) and re.search(r"1\s*feb", a, re.I), a
    assert r["investigation"]["conflicts"]


def test_missing_fact_is_not_invented(http, cid):
    r = ask(http, cid, "What is the phone number of the account manager at the courier replacing SwiftShip?")
    assert not re.search(r"\+?\d[\d\s-]{7,}\d", r["answer"]), r["answer"]


def test_trace_is_streamed_and_saved_with_the_message(http, cid):
    q = "Who is the account manager at the courier replacing SwiftShip Logistics?"
    with http.post(f"{BASE}/query/stream", json={"question": q, "conversation_id": cid},
                   stream=True, timeout=300) as resp:
        assert resp.status_code == 200
        meta = None
        for line in resp.iter_lines(decode_unicode=True):
            if line and line.startswith("data:") and meta is None:
                meta = json.loads(line[5:])
            if line and line.startswith("event: done"):
                break
    assert meta and meta["routing"] == "investigation" and meta["investigation"]["steps"]
    conv = http.get(f"{BASE}/conversations/{cid}").json()["conversation"]
    last = [m for m in conv["messages"] if m["role"] == "assistant"][-1]
    assert last["metadata"]["investigation"]["steps"]
    assert "Arjun Rao" in last["content"]
