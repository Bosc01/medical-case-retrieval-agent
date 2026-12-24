"""The demo page data, checked against the committed results it is built from."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import build_demo
from medcase.evaluate import precision_at_k

DEMO = ROOT / "demo"
PAGE = json.loads((DEMO / "data.json").read_text(encoding="utf-8"))
SAVED = build_demo.load_json("eval_runs.json")
QUERIES = build_demo.load_json("evalset.json")["queries"]
CORPUS = build_demo.load_corpus()


def words(text: str) -> list[str]:
    """Lower-case words only, so quotes, tags and line breaks cannot hide a match."""
    return re.findall(r"\w+", text.lower())


def test_data_file_is_up_to_date():
    assert (DEMO / "data.json").read_text(encoding="utf-8") == build_demo.render()


def test_averages_match_the_readme():
    assert f"{PAGE['summary']['p5_before']:.4f}" == "0.5417"
    assert f"{PAGE['summary']['p5_after']:.4f}" == "0.5917"
    assert f"{PAGE['summary']['p1_before']:.4f}" == "0.6750"
    assert f"{PAGE['summary']['p1_after']:.4f}" == "0.6583"


def test_outcome_counts_match_the_readme():
    # README: "winning on 39 queries and losing on 19", out of 120.
    outcomes = [c["outcome"] for c in PAGE["cases"]]
    assert len(outcomes) == 120
    assert (outcomes.count("helped"), outcomes.count("hurt")) == (39, 19)


def test_every_case_matches_the_evaluation_code():
    assert [c["qid"] for c in PAGE["cases"]] == [q["qid"] for q in QUERIES]
    for case in PAGE["cases"]:
        qid = case["qid"]
        qrels = SAVED["qrels"][qid]
        for column, run in (("before", "faiss-baseline"), ("after", "rerank-medcpt")):
            ranking = SAVED["runs"][run][qid]
            assert case[f"hits_{column}"] / 5 == precision_at_k(ranking, qrels, 5)
            shown = {r[column]: r["pmid"] for r in case["results"]}
            assert [shown[rank] for rank in range(1, 6)] == ranking[:5]
            assert all(ranking[rank - 1] == pmid for rank, pmid in shown.items())
        for result in case["results"]:
            assert result["relevant"] == (qrels.get(result["pmid"], 0) > 0)


def test_only_the_last_rarity_row_is_significant():
    # The page says so in words, so the saved p-values have to agree.
    rows = build_demo.load_json("relevance_sweep.json")["rows"]
    assert [row["p_bootstrap"] < 0.05 for row in rows] == [False] * 5 + [True]


def test_data_file_holds_only_the_allowed_text():
    assert set(PAGE) == {"summary", "rarity", "titles", "cases"}
    for pmid, title in PAGE["titles"].items():
        assert title == CORPUS[pmid]["title"]
    for case in PAGE["cases"]:
        assert set(case) == {
            "qid", "descriptors", "hits_before", "hits_after", "outcome", "results",
        }
        assert set(case["descriptors"]) <= set(CORPUS[case["qid"]]["mesh_major"])
        for result in case["results"]:
            assert set(result) == {"pmid", "before", "after", "relevant", "shared"}
            assert set(result["shared"]) <= set(case["descriptors"])


@pytest.mark.parametrize("path", sorted(DEMO.iterdir()), ids=lambda p: p.name)
def test_no_abstract_or_query_text_is_published(path):
    # Report titles are allowed, so they are cut out first. What is left must
    # not contain a sentence from an abstract, or eight words in a row.
    # Sentences under four words ("Case report.") are too short to identify.
    text = path.read_text(encoding="utf-8")
    for title in sorted(PAGE["titles"].values(), key=len, reverse=True):
        text = text.replace(json.dumps(title, ensure_ascii=False), " | ")
    page_words = words(text)
    joined = f" {' '.join(page_words)} "
    runs = {tuple(page_words[i : i + 8]) for i in range(len(page_words) - 7)}

    sources = [r["abstract"] for r in CORPUS.values()] + [q["query"] for q in QUERIES]
    for source in sources:
        for sentence in re.split(r"(?<=[.!?])\s+", source):
            sentence_words = words(sentence)
            if len(sentence_words) >= 4:
                assert f" {' '.join(sentence_words)} " not in joined, sentence
        source_words = words(source)
        for i in range(len(source_words) - 7):
            assert tuple(source_words[i : i + 8]) not in runs, source_words[i : i + 8]


def test_page_loads_nothing_from_other_sites():
    html = (DEMO / "index.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in html
    loaded = re.findall(r"<(?:script|link|img|iframe)[^>]*?(?:src|href)=\"([^\"]+)\"", html)
    assert loaded and all((DEMO / name).is_file() for name in loaded)
    code = (DEMO / "app.js").read_text(encoding="utf-8")
    assert re.findall(r"fetch\((.*?)\)", code) == ['"data.json"']
    assert "url(" not in (DEMO / "style.css").read_text(encoding="utf-8")
