"""Grounded answer generation for the Medical Case Retrieval Agent.

Retrieval and reranking decide which cases a clinician sees. This stage decides
what is said about them, and it is the only stage that can invent a clinical
claim. So the model has to fill in a fixed form: for every claim, a sentence
copied from one case and that case's PMID. Code then checks each claim against
the text that was sent, and a claim that fails is dropped before anyone sees it.

What the check proves: the case exists, it was in the prompt, it holds the
quoted words, and it holds every number in the claim. What it cannot prove: that
the claim is a fair reading of the quote.

Two paths, and which one ran is always visible on ``AnswerResult``:

* a Claude call, when ANTHROPIC_API_KEY is set;
* an extractive fallback that copies sentences out of the retrieved abstracts,
  used when no key is set. ``used_fallback=True`` means the text was assembled
  by string handling, so it reads like excerpts because it is excerpts.

The HTTP call is stdlib ``urllib`` so the pipeline carries no client
dependency. Swapping providers means rewriting ``_message`` and nothing else.
"""

from __future__ import annotations

import json
import logging
import os
import re
import ssl
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence

try:
    # A TLS-intercepting proxy breaks this call exactly as it breaks
    # E-utilities, so share corpus.py's trust store instead of rebuilding it.
    from .corpus import _ssl_context
except ImportError:  # imported as a loose module, or corpus.py restructured

    def _ssl_context() -> ssl.SSLContext:
        return ssl.create_default_context()


logger = logging.getLogger(__name__)

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 3000
FALLBACK_MODEL = "extractive-fallback"

_TRUNC_MARK = " [case text truncated to fit context budget]"

# Sentence starts are "not lowercase ASCII" rather than "A-Z" so an accented or
# CJK opening word still ends a sentence; "8.2 ng/mL" stays intact because the
# following character is lowercase. CJK stops usually carry no trailing space.
_SENTENCE_RE = re.compile(r"(?:(?<=[.!?])\s+|(?<=[。！？])\s*)(?=[(\[]|[^\Wa-z\d_])")
_WORD_RE = re.compile(r"[^\W_]{3,}")

# Words that match everything and therefore rank nothing.
_STOP = frozenset(
    """a an and are as at be but by for from had has have how in into is it its of on or
    that the their then there these this to was were what when which who why with
    patient patient's case report reports""".split()
)

# A shorter quote, such as "the patient", is found in almost every case.
MIN_QUOTE_WORDS = 5

SYSTEM_PROMPT = """You are a literature synthesis assistant for clinicians. You are \
given a clinical question and a numbered list of published case reports from PubMed.

Rules, in priority order:
1. Use only the numbered cases in this prompt. Do not draw on background knowledge.
2. Make 3 to 6 claims that help answer the question. For each one, first copy one
   passage word for word from a single case as the quote, then give that case's PMID,
   then state the claim in one sentence. The claim may say only what its quote says.
3. Set cases_fit to false, and return no claims, when the cases are about something
   else and do not help with the question. Do not fill the gap from memory.
4. Do not diagnose, and do not recommend treatment or management for a real patient.
5. In not_covered, say in one or two sentences what the question asks that these cases
   do not answer, and where the cases disagree. These are case reports: they show that
   something has been observed, never how often."""

_TEXT = {"type": "string"}
SCHEMA = {
    "type": "object",
    # The model writes the fields in this order: the quote first, then the claim.
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"quote": _TEXT, "pmid": _TEXT, "claim": _TEXT},
                "required": ["quote", "pmid", "claim"],
                "additionalProperties": False,
            },
        },
        "not_covered": _TEXT,
        "cases_fit": {"type": "boolean"},
    },
    "required": ["claims", "not_covered", "cases_fit"],
    "additionalProperties": False,
}

NO_SUPPORT = "The retrieved cases do not support an answer to this question."
CAVEAT = (
    "These are case reports: they show that something has been observed, not how often. "
    "Review by a qualified clinician is required; this is not a diagnosis or a "
    "recommendation for any real patient."
)


class GenerationError(RuntimeError):
    """The model call failed. Raised instead of returning invented text."""


@dataclass
class Claim:
    """One sentence of the answer, with the words it rests on."""

    text: str
    pmid: str
    quote: str
    problem: str | None = None  # why it was dropped, None when it passed


@dataclass
class AnswerResult:
    """An answer plus the evidence trail needed to audit it.

    ``grounded`` is True when no claim had to be dropped. ``claims`` are the ones
    shown in ``text``; ``dropped`` are the ones that failed ``check_claim``.
    """

    text: str
    citations: list[str] = field(default_factory=list)
    model: str = ""
    grounded: bool = False
    prompt_tokens_estimate: int = 0
    used_fallback: bool = False
    claims: list[Claim] = field(default_factory=list)
    dropped: list[Claim] = field(default_factory=list)
    supported: bool = True
    usage: dict[str, int] = field(default_factory=dict)


def _message(
    *,
    api_key: str,
    model: str,
    system: str,
    content: str,
    url: str | None = None,
    timeout: float = 90.0,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Ask the model once. Returns the filled-in form and the token counts.

    ``url`` resolves at call time rather than in the signature, so pointing the
    module at a different endpoint actually works.
    """
    url = url or API_URL
    payload = json.dumps(
        {
            "model": model,
            "max_tokens": MAX_TOKENS,
            # Off: with no tools in the call, there is nothing to think between.
            "thinking": {"type": "between_tools"},
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "x-api-key": api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            body = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise GenerationError(f"{url} returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GenerationError(f"could not reach {url}: {getattr(exc, 'reason', exc)}") from exc
    except json.JSONDecodeError as exc:
        raise GenerationError(f"{url} returned a non-JSON body: {exc}") from exc

    try:
        text = next(b["text"] for b in body["content"] if b.get("type") == "text")
        form = json.loads(text)
        for item in form["claims"]:
            item["quote"], item["pmid"], item["claim"]
        form["not_covered"], form["cases_fit"]
    except (KeyError, TypeError, StopIteration, AttributeError, json.JSONDecodeError) as exc:
        raise GenerationError(f"unusable answer from the model: {body!r:.500}") from exc
    usage = body.get("usage") or {}
    return form, {k: int(usage.get(f"{k}_tokens") or 0) for k in ("input", "output")}


_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_SAME = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "‐": "-", "‑": "-", "–": "-", "—": "-", "−": "-"})


def _plain(text: str) -> str:
    """Lowercase, with one kind of quote, dash, and space. The words stay as they are."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_SAME).lower().split())


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(_plain(text)))


def check_claim(claim: Claim, cases: dict[str, str]) -> str | None:
    """Why this claim cannot be shown, or None. ``cases`` maps a PMID to the text sent."""
    source = cases.get(claim.pmid)
    if source is None:
        return "the cited case was not in the prompt"
    quote = _plain(claim.quote).strip(" .\"'")
    if len(quote.split()) < MIN_QUOTE_WORDS:
        return "the quote is too short to check"
    if quote not in _plain(source):
        return "the quote is not in the cited case"
    # The PMID itself may be repeated in the claim.
    extra = _numbers(claim.text) - _numbers(source) - {claim.pmid}
    if extra:
        return f"numbers that are not in the cited case: {', '.join(sorted(extra))}"
    return None


def _pmid_of(doc: Any) -> str:
    value = getattr(doc, "pmid", None)
    if value is None and isinstance(doc, dict):
        value = doc.get("pmid")
    return str(value) if value else ""


def _title_of(doc: Any) -> str:
    value = getattr(doc, "title", None)
    if value is None and isinstance(doc, dict):
        value = doc.get("title")
    return str(value) if value else ""


def _citation_of(doc: Any) -> str:
    cite = getattr(doc, "citation", None)
    if callable(cite):
        return str(cite())
    pmid = _pmid_of(doc)
    return f"PMID {pmid}" if pmid else "unknown source"


def _body_of(scored: Any) -> str:
    """Abstract alone when the record has one, else the full scored text.

    Used only for pulling quotes: the title already sits on the header line, so
    quoting it back spends one of the two sentences the reader gets per case.
    """
    doc = scored.document
    abstract = getattr(doc, "abstract", None)
    if abstract is None and isinstance(doc, dict):
        abstract = doc.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        return abstract
    return scored.text


def _case_block(number: int, scored: Any) -> str:
    """One numbered case as it appears in the prompt.

    ``ScoredDocument.text`` already carries title + abstract, so the header adds
    only the identifier the model is required to cite.
    """
    return f"[{number}] {_citation_of(scored.document)}\n{scored.text}".strip()


def _truncate_block(block: str, budget: int) -> str:
    """Cut a case block's body, never its header line.

    The header carries the PMID the answer has to cite. Slicing the block as one
    string throws that away first at small budgets, leaving a numbered case with
    no identifier attached to it -- evidence the reader cannot trace. So the
    header survives even when it alone exceeds the budget.
    """
    header, _, body = block.partition("\n")
    room = budget - len(header) - len(_TRUNC_MARK)
    if room <= 0:
        return header + _TRUNC_MARK
    return f"{header}\n{body[:room]}{_TRUNC_MARK}"


def _fit_to_budget(blocks: list[str], budget: int) -> tuple[list[str], int]:
    """Drop whole cases from the bottom until the context fits.

    Lowest-ranked first, because the reranker already put the least relevant
    case there. A single case larger than the whole budget is truncated rather
    than dropped, with a marker so the cut is visible to the model and in logs.
    """
    kept = list(blocks)
    sep = 2  # blank line between blocks
    while len(kept) > 1 and sum(len(b) + sep for b in kept) > budget:
        kept.pop()
    dropped = len(blocks) - len(kept)
    if kept and len(kept[0]) > budget:
        kept[0] = _truncate_block(kept[0], budget)
    return kept, dropped


def _sentences(text: str) -> list[str]:
    """Split on paragraphs first, then on sentence punctuation.

    ``CaseRecord.text`` joins title and abstract with a blank line, and a title
    carries no terminal punctuation -- splitting on punctuation alone quotes the
    title welded to the abstract's first sentence.
    """
    out: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        out.extend(s.strip() for s in _SENTENCE_RE.split(block.strip()) if s.strip())
    return out


def _keywords(query: str) -> set[str]:
    return {w for w in _WORD_RE.findall(query.lower()) if w not in _STOP}


def _render(claims: list[Claim], not_covered: str, citations: list[str]) -> str:
    lines = [f"- {c.text} (PMID {c.pmid})" for c in claims] or [NO_SUPPORT]
    if not_covered:
        lines += ["", f"Not covered: {not_covered}"]
    if citations:
        lines += ["", "Cases used: " + ", ".join(f"PMID {p}" for p in citations)]
    return "\n".join([*lines, "", CAVEAT])


class CaseAnswerGenerator:
    """Turns reranked cases into an answer that cites them.

    Without an API key the object is still usable: ``generate`` returns an
    extractive summary of the real abstracts rather than a simulated model
    answer, so the pipeline stays runnable and stays honest about what produced
    the text.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        max_context_chars: int = 20000,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY") or ""
        self.max_context_chars = max_context_chars

    @property
    def available(self) -> bool:
        """True when a key is configured, i.e. when the model path can run."""
        return bool(self.api_key)

    # -- prompt ---------------------------------------------------------

    def build_prompt(self, query: str, cases: Sequence[Any]) -> tuple[str, int]:
        """User message for ``cases``, plus how many cases were dropped."""
        blocks = [_case_block(i + 1, sc) for i, sc in enumerate(cases)]
        kept, dropped = _fit_to_budget(blocks, self.max_context_chars)
        if dropped:
            logger.info(
                "dropped %d lowest-ranked case(s) to fit %d chars",
                dropped,
                self.max_context_chars,
            )
        body = "\n\n".join(kept)
        prompt = (
            f"Clinical question:\n{query.strip()}\n\n"
            f"Retrieved case reports ({len(kept)}):\n\n{body}\n\n"
            "Answer the question using only these cases."
        )
        return prompt, dropped

    # -- generation -----------------------------------------------------

    def generate(
        self, query: str, scored_docs: Sequence[Any], max_cases: int = 5
    ) -> AnswerResult:
        """Answer ``query`` from the top ``max_cases`` reranked documents.

        ``scored_docs`` is expected best-first, as ``CrossEncoderReranker.rerank``
        returns it. Raises ``GenerationError`` if the model call fails; callers
        that would rather degrade than fail can catch it and call
        ``extractive_answer``.
        """
        if max_cases < 0:
            # [:-1] would quietly drop the last case instead of failing.
            raise ValueError(f"max_cases must be >= 0, got {max_cases}")
        cases = list(scored_docs)[:max_cases]
        if not cases:
            return AnswerResult(
                text=(
                    "Retrieval returned no cases for this question, so there is "
                    "nothing to synthesise. No answer is given."
                ),
                citations=[],
                model="none",
                grounded=True,
                prompt_tokens_estimate=0,
                used_fallback=True,
            )

        if not self.available:
            logger.info("no ANTHROPIC_API_KEY configured; using extractive fallback")
            return self.extractive_answer(query, cases)

        prompt, dropped_cases = self.build_prompt(query, cases)
        form, usage = _message(
            api_key=self.api_key, model=self.model, system=SYSTEM_PROMPT, content=prompt
        )

        # Only the cases that fit into the prompt may be cited.
        sent = cases[: len(cases) - dropped_cases]
        texts = {_pmid_of(sc.document): sc.text for sc in sent}
        kept: list[Claim] = []
        dropped: list[Claim] = []
        for item in form["claims"]:
            pmid = re.sub(r"\D", "", str(item["pmid"]))
            claim = Claim(text=str(item["claim"]).strip(), pmid=pmid, quote=str(item["quote"]).strip())
            claim.problem = check_claim(claim, texts)
            (dropped if claim.problem else kept).append(claim)
        for claim in dropped:
            logger.warning("dropped a claim (%s): %s", claim.problem, claim.text)

        supported = bool(form["cases_fit"]) and bool(kept)
        if not supported:
            kept = []
        citations = list(dict.fromkeys(c.pmid for c in kept))
        return AnswerResult(
            text=_render(kept, str(form["not_covered"]).strip(), citations),
            citations=citations,
            model=self.model,
            grounded=not dropped,
            prompt_tokens_estimate=self._estimate_tokens(SYSTEM_PROMPT + prompt),
            used_fallback=False,
            claims=kept,
            dropped=dropped,
            supported=supported,
            usage=usage,
        )

    def extractive_answer(self, query: str, cases: Sequence[Any]) -> AnswerResult:
        """Quote the retrieved abstracts instead of writing about them.

        Sentences are copied verbatim and picked by word overlap with the query,
        so nothing here is generated: it is retrieval output reformatted, which
        is the only thing that can be said truthfully with no model in the loop.
        """
        blocks = [_case_block(i + 1, sc) for i, sc in enumerate(cases)]
        kept, dropped = _fit_to_budget(blocks, self.max_context_chars)
        used = list(cases)[: len(kept)]

        keys = _keywords(query)
        parts = [
            "No language model was called (no API key configured). Below are "
            "sentences copied verbatim from the retrieved case reports, ranked by "
            "the cross-encoder and selected by overlap with the question. Nothing "
            "is synthesised, and no clinical claim is made beyond what each "
            "abstract states.",
            "",
            f"Question: {query.strip()}",
            "",
        ]
        citations: list[str] = []
        for i, scored in enumerate(used, start=1):
            doc = scored.document
            pmid = _pmid_of(doc)
            if pmid:
                citations.append(pmid)
            title = _title_of(doc) or "(no title)"
            parts.append(f"[{i}] {title} -- {_citation_of(doc)}")
            for sentence in self._salient_sentences(_body_of(scored), keys):
                parts.append(f'    "{sentence}" (PMID {pmid})' if pmid else f'    "{sentence}"')
            parts.append("")

        if dropped:
            parts.append(
                f"{dropped} lower-ranked case(s) omitted to stay within "
                f"{self.max_context_chars} characters of context."
            )
        parts.append(CAVEAT)
        text = "\n".join(parts).strip()
        return AnswerResult(
            text=text,
            citations=citations,
            model=FALLBACK_MODEL,
            grounded=True,
            prompt_tokens_estimate=self._estimate_tokens(text),
            used_fallback=True,
        )

    @staticmethod
    def _salient_sentences(text: str, keys: set[str], limit: int = 2) -> list[str]:
        """Highest query-overlap sentences, kept in their original order."""
        sentences = _sentences(text)
        if not sentences:
            return []
        scored = sorted(
            enumerate(sentences),
            key=lambda pair: (-len(keys & _keywords(pair[1])), pair[0]),
        )
        chosen = sorted(idx for idx, _ in scored[:limit])
        return [sentences[i] for i in chosen]

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough chars/4 heuristic -- an estimate, not a tokenizer count."""
        return len(text) // 4
