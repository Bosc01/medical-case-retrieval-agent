"""The answer step: a claim is shown only when its source holds it.

The model is a small local server that replies with a prepared answer, so the
real request, the real parsing, and the real checks all run without a key.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import medcase.generate as gen
from medcase.corpus import CaseRecord
from medcase.generate import CaseAnswerGenerator, Claim, GenerationError, check_claim
from medcase.reranker import ScoredDocument

STROKE = CaseRecord(
    pmid="40000001",
    title="Stroke after a snake bite",
    abstract="A 39-year-old woman developed left-sided weakness 6 hours after the bite. "
    "Her platelet count fell to 12,000 and she recovered over 3 weeks.",
)
RASH = CaseRecord(
    pmid="40000002",
    title="A rash after a new drug",
    abstract="A 61-year-old man developed a rash 10 days after he started the drug.",
)
GOOD = {
    "quote": "A 39-year-old woman developed left-sided weakness 6 hours after the bite.",
    "pmid": "40000001",
    "claim": "Weakness on one side began 6 hours after a snake bite in a 39-year-old woman.",
}


def scored(*records):
    return [ScoredDocument(document=r, text=r.text, rerank_score=1.0) for r in records]


def form(*claims, not_covered="How often this happens.", cases_fit=True):
    return {"claims": list(claims), "not_covered": not_covered, "cases_fit": cases_fit}


@pytest.fixture
def model(monkeypatch):
    """A local server in place of the API. Set ``reply`` and ``status``, read ``seen``."""

    class Handler(BaseHTTPRequestHandler):
        reply, status, seen = form(GOOD), 200, []

        def do_POST(self):
            size = int(self.headers["content-length"])
            Handler.seen.append(({k.lower(): v for k, v in self.headers.items()}, json.loads(self.rfile.read(size))))
            text = Handler.reply if isinstance(Handler.reply, str) else json.dumps(Handler.reply)
            body = {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 9, "output_tokens": 4}}
            self.send_response(Handler.status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(gen, "API_URL", f"http://127.0.0.1:{server.server_port}/v1/messages")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield Handler
    server.shutdown()
    server.server_close()


def answer(*records):
    return CaseAnswerGenerator(api_key="test-key").generate("Weakness after a bite?", scored(*records))


def test_a_checked_claim_is_shown_with_its_source(model):
    result = answer(STROKE, RASH)
    assert result.supported and result.grounded and not result.used_fallback
    assert result.citations == ["40000001"]
    assert f"- {GOOD['claim']} (PMID 40000001)" in result.text
    assert "Not covered: How often this happens." in result.text
    assert result.usage == {"input": 9, "output": 4}


def test_the_request_holds_the_cases_and_the_form(model):
    answer(STROKE, RASH)
    headers, body = model.seen[-1]
    assert headers["x-api-key"] == "test-key"
    prompt = body["messages"][0]["content"]
    assert STROKE.abstract in prompt and RASH.abstract in prompt
    assert body["output_config"]["format"]["schema"] == gen.SCHEMA


CASES = {r.pmid: r.text for r in (STROKE, RASH)}


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"pmid": "49999999"}, "not in the prompt"),
        ({"pmid": "40000002"}, "quote is not in the cited case"),
        ({"quote": "A woman developed weakness on the left soon after the bite."}, "quote is not in the cited case"),
        ({"quote": "the bite"}, "too short"),
        ({"claim": "Weakness began 9 hours after the bite."}, "numbers that are not in the cited case: 9"),
        ({"claim": "The platelet count fell to 1,200."}, "numbers that are not in the cited case: 1,200"),
    ],
)
def test_a_claim_without_support_is_dropped(model, change, problem):
    model.reply = form(GOOD, GOOD | change)
    result = answer(STROKE, RASH)
    assert [c.text for c in result.claims] == [GOOD["claim"]]
    assert len(result.dropped) == 1 and problem in result.dropped[0].problem
    assert not result.grounded
    assert result.text.count("\n- ") + result.text.startswith("- ") == 1


@pytest.mark.parametrize(
    "quote",
    [
        "a 39‑year‑old woman developed left–sided weakness 6 hours after the bite",
        "“A 39-year-old woman developed\n left-sided weakness 6 hours after the bite.”",
    ],
)
def test_other_dashes_quotes_and_spaces_are_the_same_words(quote):
    assert check_claim(Claim(text=GOOD["claim"], pmid="40000001", quote=quote), CASES) is None


@pytest.mark.parametrize("reply", [form(cases_fit=False), form(GOOD, cases_fit=False), form(GOOD | {"pmid": "1"}), form()])
def test_no_support_gives_no_claims(model, reply):
    model.reply = reply
    result = answer(STROKE)
    assert not result.supported
    assert result.citations == [] and result.claims == []
    assert result.text.startswith(gen.NO_SUPPORT)


@pytest.mark.parametrize("reply", ["not json", "{}", "[]", '{"claims": [{"quote": "x"}], "not_covered": "", "cases_fit": true}'])
def test_an_unusable_reply_is_an_error(model, reply):
    model.reply = reply
    with pytest.raises(GenerationError, match="unusable answer"):
        answer(STROKE)


def test_a_refused_call_is_an_error(model):
    model.status = 529
    with pytest.raises(GenerationError, match="HTTP 529"):
        answer(STROKE)


def test_a_case_that_did_not_fit_cannot_be_cited(model):
    small = CaseAnswerGenerator(api_key="test-key", max_context_chars=len(RASH.text) + 60)
    result = small.generate("Weakness after a bite?", scored(RASH, STROKE))
    assert STROKE.abstract not in model.seen[-1][1]["messages"][0]["content"]
    assert not result.supported


def test_without_a_key_the_answer_is_only_copied_sentences(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = CaseAnswerGenerator().generate("Weakness after a bite?", scored(STROKE))
    assert result.used_fallback
    quoted = [line.split('"')[1] for line in result.text.splitlines() if line.startswith('    "')]
    assert quoted and all(q in STROKE.text for q in quoted)


def test_no_cases_means_no_model_call(model):
    model.seen.clear()
    result = answer()
    assert "no cases" in result.text and model.seen == []


def test_the_unrelated_cases_really_are_unrelated():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_answers import TOP_K, build_calls

    root = Path(__file__).resolve().parents[1]
    qrels = {q["qid"]: q["qrels"] for q in json.loads((root / "data" / "evalset.json").read_text())["queries"]}
    calls = build_calls(40, 20)
    assert calls == build_calls(40, 20)
    assert [c["arm"] for c in calls].count("wrong") == 20
    for call in calls:
        assert len(set(call["pmids"])) == TOP_K and call["qid"] not in call["pmids"]
        if call["arm"] == "wrong":
            assert not set(call["pmids"]) & set(qrels[call["qid"]])


def test_the_score_counts_every_claim(model):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_answers import run_one, summarize

    model.reply = form(GOOD, GOOD | {"claim": "It began 9 hours later."})
    by_pmid = {r.pmid: r for r in (STROKE, RASH)}
    generator = CaseAnswerGenerator(api_key="test-key")
    rows = [
        run_one({"qid": "1", "arm": arm, "query": "q", "pmids": ["40000001"]}, generator, by_pmid)
        for arm in ("right", "wrong")
    ]
    s = summarize(rows, generator.model)
    assert s["right_cases"]["claims_written"] == 2 and s["right_cases"]["claims_that_passed"] == 1
    assert s["wrong_cases"] == {"questions": 1, "refused": 0}
    assert s["errors"] == 0


def test_the_saved_results_still_hold():
    """Today's checks give the saved verdict on every saved claim, and the README agrees."""
    root = Path(__file__).resolve().parents[1]
    saved = json.loads((root / "data" / "answer_results.json").read_text())
    records = (json.loads(line) for line in (root / "data" / "corpus.jsonl").read_text().splitlines())
    text = {r["pmid"]: f"{r['title']}\n\n{r['abstract']}".strip() for r in records}
    for row in saved["answers"]:
        cases = {p: text[p] for p in row["pmids"]}
        for c in row["claims"] + row["dropped"]:
            assert check_claim(Claim(c["text"], c["pmid"], c["quote"]), cases) == c["problem"]

    right = [r for r in saved["answers"] if r["arm"] == "right"]
    wrong = [r for r in saved["answers"] if r["arm"] == "wrong"]
    passed = sum(len(r["claims"]) for r in right)
    written = passed + sum(len(r["dropped"]) for r in right)
    readme = (root / "README.md").read_text()
    assert f"| {passed} of {written} |" in readme
    assert f"| {sum(not r['supported'] for r in wrong)} of {len(wrong)} |" in readme

    reading = json.loads((root / "data" / "answer_reading.json").read_text())
    assert reading["of"] == passed
    assert reading["supported_by_the_abstract"] + len(reading["not_supported"]) == reading["sampled"]
