"""Test the answer step on saved rankings. Calls the API and costs credit.

    python scripts/eval_answers.py --plan     # count the calls, no API calls
    python scripts/eval_answers.py            # needs ANTHROPIC_API_KEY
    python scripts/eval_answers.py --show 3   # print saved answers next to their quotes

Two arms, on the same questions:

* right cases: the five cases that the reranker picked for the question;
* wrong cases: five cases that share no specific MeSH descriptor with it. The
  only good answer is that the cases do not support one.

No embedding model or index is needed, because the rankings are already saved in
data/eval_runs.json. The score comes from ``check_claim``, so it shows whether
each claim points to real words and real numbers. It does not show whether the
claim is a fair reading of them; that takes a person.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medcase.corpus import load_corpus
from medcase.generate import DEFAULT_MODEL, CaseAnswerGenerator, GenerationError
from medcase.reranker import ScoredDocument

OUT = ROOT / "data" / "answer_results.json"
PRICES = {"claude-sonnet-5-5": {"input": 2.0, "output": 10.0}}  # dollars per million tokens
TOP_K = 5
SEED = 0


def question_for(query: str) -> str:
    return (
        "What do these published cases report about the diagnosis, course, and complications of "
        f"presentations like this one?\n\n{query}"
    )


def build_calls(n_right: int, n_wrong: int) -> list[dict]:
    """The first questions in the saved order, so nobody picks them."""
    queries = json.loads((ROOT / "data" / "evalset.json").read_text())["queries"]
    ranked = json.loads((ROOT / "data" / "eval_runs.json").read_text())["runs"]["rerank-medcpt"]
    pmids = sorted(r.pmid for r in load_corpus(ROOT / "data" / "corpus.jsonl"))
    calls = [
        {"qid": q["qid"], "arm": "right", "query": q["query"], "pmids": ranked[q["qid"]][:TOP_K]}
        for q in queries[:n_right]
    ]
    rng = random.Random(SEED)
    for q in queries[:n_wrong]:
        # Nothing related by label, and nothing that either search stage found.
        near = {q["qid"], *q["qrels"], *ranked[q["qid"]]}
        far = [p for p in pmids if p not in near]
        calls.append({"qid": q["qid"], "arm": "wrong", "query": q["query"], "pmids": rng.sample(far, TOP_K)})
    return calls


def run_one(call: dict, generator: CaseAnswerGenerator, by_pmid: dict) -> dict:
    docs = [ScoredDocument(document=by_pmid[p], text=by_pmid[p].text, rerank_score=0.0) for p in call["pmids"]]
    row = {k: call[k] for k in ("qid", "arm", "pmids")}
    start = time.perf_counter()
    try:
        a = generator.generate(question_for(call["query"]), docs)
    except GenerationError as exc:
        return row | {"error": str(exc)[:300]}
    return row | {
        "error": None,
        "seconds": round(time.perf_counter() - start, 2),
        "supported": a.supported,
        "claims": [asdict(c) for c in a.claims],
        "dropped": [asdict(c) for c in a.dropped],
        "text": a.text,
        "usage": a.usage,
    }


def summarize(rows: list[dict], model: str) -> dict:
    ok = [r for r in rows if not r["error"]]
    right = [r for r in ok if r["arm"] == "right"]
    wrong = [r for r in ok if r["arm"] == "wrong"]
    shown = sum(len(r["claims"]) for r in right)
    dropped = [c for r in right for c in r["dropped"]]
    tokens = {k: sum(r["usage"][k] for r in ok) for k in ("input", "output")}
    price = PRICES.get(model)
    seconds = [r["seconds"] for r in ok]
    return {
        "calls": len(rows),
        "errors": len(rows) - len(ok),
        "right_cases": {
            "questions": len(right),
            "answered": sum(r["supported"] for r in right),
            "claims_written": shown + len(dropped),
            "claims_that_passed": shown,
            "claims_dropped": dict(Counter(c["problem"].split(":")[0] for c in dropped)),
        },
        "wrong_cases": {"questions": len(wrong), "refused": sum(not r["supported"] for r in wrong)},
        "median_seconds": round(statistics.median(seconds), 2) if seconds else None,
        "tokens": tokens,
        "cost_usd": round(sum(tokens[k] * price[k] for k in tokens) / 1e6, 4) if price else None,
    }


def commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test the answer step on saved rankings.")
    ap.add_argument("--right", type=int, default=40, help="questions with their own cases")
    ap.add_argument("--wrong", type=int, default=20, help="questions with unrelated cases")
    ap.add_argument("--plan", action="store_true", help="count the calls and stop")
    ap.add_argument("--show", type=int, metavar="N", help="print N saved answers and stop")
    args = ap.parse_args(argv)

    if args.show:
        for row in json.loads(OUT.read_text())["answers"][: args.show]:
            print(f"\n=== {row['qid']} ({row['arm']} cases)\n{row.get('text') or row['error']}")
            for c in row.get("claims", []):
                print(f"\n  claim: {c['text']}\n  quote: {c['quote']} (PMID {c['pmid']})")
        return 0

    by_pmid = {r.pmid: r for r in load_corpus(ROOT / "data" / "corpus.jsonl")}
    calls = build_calls(args.right, args.wrong)
    chars = sum(len(by_pmid[p].text) for c in calls for p in c["pmids"])
    price = PRICES[DEFAULT_MODEL]
    # 3 characters a token and 1,200 written tokens a call are both on the high side.
    guess = ((chars / 3 + 1500 * len(calls)) * price["input"] + 1200 * len(calls) * price["output"]) / 1e6
    print(f"{len(calls)} calls to {DEFAULT_MODEL}, about ${guess:.2f} at most (estimate).")
    if args.plan:
        return 0

    generator = CaseAnswerGenerator()
    if not generator.available:
        print("Set ANTHROPIC_API_KEY first.")
        return 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda c: run_one(c, generator, by_pmid), calls))
    summary = summarize(rows, generator.model)
    result = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": generator.model,
        "code_commit": commit(),
        "summary": summary,
        "answers": rows,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
