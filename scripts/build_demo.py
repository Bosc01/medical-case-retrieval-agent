"""Write demo/data.json, the data behind the public demo page.

Everything comes from files already committed in data/. No model is run and
nothing is measured again. Only titles, PMIDs, ranks and MeSH descriptors are
written: abstracts belong to their authors, and the query text is taken from
abstracts, so neither goes into demo/.

    python scripts/build_demo.py           write demo/data.json
    python scripts/build_demo.py --check   fail if demo/data.json is out of date

Standard library only, so the Pages workflow can run it without installing
anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "demo" / "data.json"
BEFORE, AFTER = "faiss-baseline", "rerank-medcpt"
K = 5


def load_json(name: str) -> dict:
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))


def load_corpus() -> dict[str, dict]:
    lines = (ROOT / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["pmid"]: r for r in map(json.loads, lines)}


def hits(ranking: list[str], qrels: dict[str, int], k: int = K) -> int:
    """Relevant results in the top k. P@k in medcase/evaluate.py is this over k."""
    return sum(1 for pmid in ranking[:k] if qrels.get(pmid, 0) > 0)


def build_case(query: dict, before: list[str], after: list[str], corpus: dict) -> dict:
    qrels, descriptors = query["qrels"], query["anchors"]
    if set(before) != set(after):
        raise ValueError(f"{query['qid']}: the two rankings hold different reports")

    results = []
    for pmid in dict.fromkeys(before[:K] + after[:K]):
        shared = [d for d in descriptors if d in corpus[pmid]["mesh_terms"]]
        relevant = qrels.get(pmid, 0) > 0
        if relevant != bool(shared):
            raise ValueError(f"{query['qid']}: label for {pmid} does not match its MeSH terms")
        results.append({
            "pmid": pmid,
            "before": before.index(pmid) + 1,
            "after": after.index(pmid) + 1,
            "relevant": relevant,
            "shared": shared,
        })

    hits_before, hits_after = hits(before, qrels), hits(after, qrels)
    if hits_after > hits_before:
        outcome = "helped"
    elif hits_after < hits_before:
        outcome = "hurt"
    else:
        outcome = "same"
    return {
        "qid": query["qid"],
        "descriptors": descriptors,
        "hits_before": hits_before,
        "hits_after": hits_after,
        "outcome": outcome,
        "results": results,
    }


def build() -> dict:
    saved = load_json("eval_runs.json")
    evalset = load_json("evalset.json")
    sweep = load_json("relevance_sweep.json")
    corpus = load_corpus()
    before, after = saved["runs"][BEFORE], saved["runs"][AFTER]

    # Cases keep the order of evalset.json. build_evalset.py shuffled it with a
    # fixed seed, so the order does not depend on how well either system did.
    cases = [
        build_case(q, before[q["qid"]], after[q["qid"]], corpus) for q in evalset["queries"]
    ]
    n = len(cases)
    shown = {c["qid"] for c in cases} | {r["pmid"] for c in cases for r in c["results"]}

    return {
        "summary": {
            "cases": n,
            "reports": len(corpus),
            "depth": len(before[cases[0]["qid"]]),
            "min_df": evalset["min_df"],
            "max_df": evalset["max_df"],
            "p5_before": sum(c["hits_before"] for c in cases) / (K * n),
            "p5_after": sum(c["hits_after"] for c in cases) / (K * n),
            "p1_before": sum(hits(before[q], saved["qrels"][q], 1) for q in before) / n,
            "p1_after": sum(hits(after[q], saved["qrels"][q], 1) for q in after) / n,
        },
        "rarity": [
            {
                "max_df": row["max_df"],
                "cases": row["n_queries"],
                "p5_before": row["baseline"],
                "p5_after": row["reranked"],
            }
            for row in sweep["rows"]
        ],
        "titles": {pmid: corpus[pmid]["title"] for pmid in sorted(shown)},
        "cases": cases,
    }


def render() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    text = render()
    if "--check" in sys.argv[1:]:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != text:
            sys.exit("demo/data.json is out of date. Run: python scripts/build_demo.py")
        print("demo/data.json is up to date")
        return
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
