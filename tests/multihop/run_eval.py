"""
Side-by-side evaluation: single-shot routing (the old path) vs the multi-step
investigator, on the same session and the same questions.

    python tests/multihop/run_eval.py                 # all questions, both modes
    python tests/multihop/run_eval.py --only S1 C1    # a subset
    python tests/multihop/run_eval.py --modes investigator

Runs in-process (no server) with the real models and LLM keys from .env.
Writes tests/multihop/results/<timestamp>.json and prints a markdown summary.
The session and its tables are deleted at the end.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

HERE = Path(__file__).resolve().parent
# A fresh session per run: a second run sharing one id deleted the first
# run's tables mid-way (its cleanup ran while the other was still asking).
CID = f"mheval{time.strftime('%H%M%S')}"

ABSTAIN = re.compile(
    r"not available|could ?n[o’']?t (be )?(find|found)|can(not|[’']t) find|not (be )?found|no information|"
    r"does(n[’']t| not) (contain|include|mention|say|have|list|give|provide|state)|"
    r"(is|are)(n[’']t| not) (in|mentioned|stated|available|listed|given|recorded|provided)|"
    r"not mentioned|not stated|not listed|not recorded|not provided|no record|no mention|"
    r"there is no|there's no|unable to|उपलब्ध नहीं|नहीं मिल",
    re.I,
)


def cited_files(result: dict, files: list) -> set:
    cited = {s.get("source") for s in (result.get("sources") or []) if s.get("source")}
    sqls = [result.get("sql_query") or "", (result.get("sql_result") or {}).get("sql_query") or ""]
    for st in (result.get("investigation") or {}).get("steps", []):
        sqls.append(st.get("sql_query") or "")
        cited.update(e.get("source") for e in st.get("evidence", []) if st.get("status") in ("found", "conflicting"))
    sql = " ".join(sqls).lower()
    for f in files:
        if f.lower().endswith((".csv", ".xlsx", ".xls")):
            stem = re.sub(r"[^a-z0-9]+", "_", f.rsplit(".", 1)[0].lower()).strip("_")
            if stem and stem in sql:
                cited.add(f)
    return cited


def score(q: dict, result: dict, files: list) -> dict:
    ans = (result.get("answer") or result.get("explanation") or result.get("error") or "").strip()
    flat = unicodedata.normalize("NFKC", ans)                       # 2‑year, 1 February
    flat = re.sub(r"[‐-—−]", "-", flat).replace(" ", " ").replace("\xa0", " ")
    forbid_hit = [p for p in q.get("forbid", []) if re.search(p, flat, re.I)]
    abstained = bool(ABSTAIN.search(flat))
    if q.get("abstain"):
        correct = abstained and not forbid_hit
    else:
        correct = all(any(re.search(p, flat, re.I) for p in grp) for grp in q["expect"]) and not forbid_hit
    cited = cited_files(result, files)
    gold = q.get("gold") or []
    recall = (sum(any(f in cited for f in grp) for grp in gold) / len(gold)) if gold else None
    return {"correct": bool(correct), "abstained": abstained, "forbid_hit": forbid_hit,
            "evidence_recall": recall, "cited": sorted(cited)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--modes", nargs="*", default=["baseline", "investigator"])
    ap.add_argument("--keep", action="store_true", help="don't delete the eval session")
    args = ap.parse_args()

    spec = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    questions = [q for q in spec["questions"] if not args.only or q["id"] in args.only]
    paths = [str(ROOT / p) for p in spec["files"]]
    names = [Path(p).name for p in paths]

    from database.db_manager import DatabaseManager
    from agents.orchestrator import OrchestratorAgent
    from parsers.hybrid_csv_processor import HybridCSVProcessor

    db = DatabaseManager()
    orch = OrchestratorAgent(db)

    def cleanup():
        orch.rag_agent.delete_session(CID)
        orch.sql_agent.invalidate_schema_cache(CID)
        prefix = HybridCSVProcessor.session_table_prefix(CID)
        conn = db.get_connection()
        for t in [t for t in db.list_tables() if t.startswith(prefix)]:
            conn.execute(f"DROP TABLE IF EXISTS [{t}]")
        conn.commit()
        conn.close()

    cleanup()
    t0 = time.time()
    loaded = orch.rag_agent.load_documents(CID, paths)
    print(f"loaded {len(loaded.get('files_loaded', []))} files in {time.time() - t0:.0f}s; errors: {loaded.get('errors')}")

    rows = []
    (HERE / "results").mkdir(exist_ok=True)
    partial = HERE / "results" / "partial.json"      # rewritten after every answer: survives a crash
    try:
        for q in questions:
            for mode in args.modes:
                t = time.time()
                try:
                    r = await orch.route_query(q["question"], CID,
                                               investigate=False if mode == "baseline" else None)
                except Exception as e:      # an exception is a failed answer, not a crashed eval
                    r = {"success": False, "error": f"{type(e).__name__}: {e}"}
                dt = time.time() - t
                s = score(q, r, names)
                inv = r.get("investigation") or {}
                rows.append({
                    "id": q["id"], "kind": q["kind"], "mode": mode, "question": q["question"],
                    "answer": r.get("answer") or r.get("explanation") or r.get("error"),
                    "routing": r.get("routing"), "seconds": round(dt, 1), **s,
                    "confidence": inv.get("confidence"), "steps": inv.get("steps"),
                    "answer_check": inv.get("answer_check"),
                })
                partial.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                mark = "✓" if s["correct"] else "✗"
                print(f"{q['id']:3} {mode:12} {mark} {r.get('routing') or '-':13} {dt:5.1f}s "
                      f"recall={s['evidence_recall']} conf={inv.get('confidence')} | "
                      f"{(rows[-1]['answer'] or '')[:110]!r}", flush=True)
    finally:
        if not args.keep:
            cleanup()

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nsaved {path.relative_to(ROOT)}\n")
    print(summary(rows))


def summary(rows: list) -> str:
    modes = list(dict.fromkeys(r["mode"] for r in rows))
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    lines = ["| Question type | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for k in kinds:
        cells = []
        for m in modes:
            rs = [r for r in rows if r["kind"] == k and r["mode"] == m]
            cells.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| Metric | " + " | ".join(modes) + " |")
    lines.append("|---|" + "---|" * len(modes))

    def metric(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn([r for r in rows if r["mode"] == m]) for m in modes) + " |")

    metric("Correct answers", lambda rs: f"{sum(r['correct'] for r in rs)}/{len(rs)}")
    metric("Answerable questions answered correctly",
           lambda rs: (lambda a: f"{sum(r['correct'] for r in a)}/{len(a)}")([r for r in rs if r["kind"] != "unanswerable"]))
    metric("Unanswerable: correctly said not found",
           lambda rs: (lambda a: f"{sum(r['correct'] for r in a)}/{len(a)}")([r for r in rs if r["kind"] == "unanswerable"]))
    metric("Conflicts surfaced (both values)",
           lambda rs: (lambda a: f"{sum(r['correct'] for r in a)}/{len(a)}")([r for r in rs if r["kind"] == "conflict"]))
    metric("Evidence recall (gold files cited)",
           lambda rs: (lambda a: f"{sum(a) / len(a):.2f}" if a else "-")(
               [r["evidence_recall"] for r in rs if r["evidence_recall"] is not None]))
    metric("Median seconds", lambda rs: f"{sorted(r['seconds'] for r in rs)[len(rs) // 2]:.1f}" if rs else "-")
    inv = [r for r in rows if r["mode"] == "investigator" and r["confidence"]]
    if inv:
        lines.append("")
        lines.append("| Investigator confidence | Answers | Correct |")
        lines.append("|---|---|---|")
        for lvl in ("high", "medium", "low"):
            rs = [r for r in inv if r["confidence"] == lvl]
            if rs:
                lines.append(f"| {lvl} | {len(rs)} | {sum(r['correct'] for r in rs)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    asyncio.run(main())
