"""The paired t-test, against hand-worked numbers and the saved rankings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from paired_t_test import BASELINE, TREATMENT, paired_t_test


def ranking(hits: int) -> list[str]:
    """Five documents, the first ``hits`` of them relevant."""
    return [f"r{i}" for i in range(hits)] + [f"x{i}" for i in range(5 - hits)]


QRELS = {q: {f"r{i}": 1 for i in range(5)} for q in "abc"}


def test_matches_hand_worked_example():
    # P@5 differences are 0.2, 0.4, 0.6: mean 0.4, sd 0.2, n 3.
    # t = 0.4 / (0.2 / sqrt(3)) = 3.4641. With 2 degrees of freedom,
    # p = 1 - t / sqrt(2 + t^2) = 0.0742, and the critical t is 4.3027.
    runs = {
        BASELINE: {q: ranking(1) for q in "abc"},
        TREATMENT: {"a": ranking(2), "b": ranking(3), "c": ranking(4)},
    }
    r = paired_t_test(runs, QRELS, 5)
    assert r["n"] == 3
    assert r["baseline"] == pytest.approx(0.2)
    assert r["reranked"] == pytest.approx(0.6)
    assert r["t"] == pytest.approx(3.4641, abs=1e-4)
    assert r["p"] == pytest.approx(0.0742, abs=1e-4)
    assert r["ci_low"] == pytest.approx(-0.0968, abs=1e-4)
    assert r["ci_high"] == pytest.approx(0.8968, abs=1e-4)


def test_pairs_by_query_not_by_position():
    runs = {
        BASELINE: {"a": ranking(1), "b": ranking(2), "c": ranking(4)},
        TREATMENT: {"c": ranking(5), "b": ranking(4), "a": ranking(2)},
    }
    # Differences by query: 0.2, 0.4, 0.2. Mean 4/15, standard error 1/15, t 4.
    assert paired_t_test(runs, QRELS, 5)["t"] == pytest.approx(4.0)


def test_rejects_runs_over_different_queries():
    runs = {BASELINE: {"a": ranking(1)}, TREATMENT: {"b": ranking(1)}}
    with pytest.raises(ValueError, match="same queries"):
        paired_t_test(runs, QRELS, 5)


@pytest.mark.parametrize(
    "k, baseline, reranked, t, p, ci",
    [
        (5, 0.5417, 0.5917, 2.8681, 0.004887, (0.0155, 0.0845)),
        (10, 0.4875, 0.5442, 3.9131, 0.000152, (0.0280, 0.0853)),
    ],
)
def test_saved_rankings_reproduce_the_readme(k, baseline, reranked, t, p, ci):
    saved = json.loads((ROOT / "data" / "eval_runs.json").read_text())
    r = paired_t_test(saved["runs"], saved["qrels"], k)
    assert r["n"] == 120
    assert r["baseline"] == pytest.approx(baseline, abs=5e-5)
    assert r["reranked"] == pytest.approx(reranked, abs=5e-5)
    assert r["t"] == pytest.approx(t, abs=5e-5)
    assert r["p"] == pytest.approx(p, abs=5e-7)
    assert (r["ci_low"], r["ci_high"]) == pytest.approx(ci, abs=5e-5)
