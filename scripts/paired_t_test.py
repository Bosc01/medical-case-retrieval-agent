"""Paired t-test on per-query precision, FAISS baseline against MedCPT reranker.

Both systems answered the same 120 queries, so each query gives one difference
(reranked minus baseline). The test asks whether the mean of those differences
is distinguishable from zero. No model is run: this replays the rankings saved
by scripts/run_eval.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medcase.evaluate import precision_at_k

BASELINE, TREATMENT = "faiss-baseline", "rerank-medcpt"


def paired_t_test(runs: dict, qrels: dict, k: int) -> dict:
    base, treat = runs[BASELINE], runs[TREATMENT]
    if set(base) != set(treat):
        raise ValueError("a paired test needs the same queries in both runs")
    a = np.array([precision_at_k(base[q], qrels[q], k) for q in base])
    b = np.array([precision_at_k(treat[q], qrels[q], k) for q in base])
    test = ttest_rel(b, a)
    ci = test.confidence_interval(0.95)
    return {
        "n": len(a),
        "baseline": float(a.mean()),
        "reranked": float(b.mean()),
        "delta": float((b - a).mean()),
        "t": float(test.statistic),
        "p": float(test.pvalue),
        "ci_low": float(ci.low),
        "ci_high": float(ci.high),
    }


def main() -> None:
    saved = json.loads((ROOT / "data" / "eval_runs.json").read_text())
    for k in (5, 10):
        r = paired_t_test(saved["runs"], saved["qrels"], k)
        print(f"P@{k}  (n={r['n']} paired queries)")
        print(f"  {BASELINE} mean  {r['baseline']:.4f}")
        print(f"  {TREATMENT} mean   {r['reranked']:.4f}")
        print(f"  mean difference      {r['delta']:+.4f}")
        print(f"  t({r['n'] - 1})               {r['t']:.4f}")
        print(f"  p (two-sided)        {r['p']:.6f}")
        print(f"  95% CI of difference [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]\n")


if __name__ == "__main__":
    main()
