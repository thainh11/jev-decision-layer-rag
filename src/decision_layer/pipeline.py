from decision_layer.citation import judge_citations
from decision_layer.generate import build_prompt
from decision_layer.guard import run_guard
from decision_layer.injection import drop_injections
from decision_layer.rerank import apply_relevance, cap_passages, score_passages
from decision_layer.sufficiency import allow_sufficiency
from decision_layer.thresholds import Thresholds
from decision_layer.types import ABSTAIN_TOKEN, Decision, Passage


class GenerateError(Exception):
    pass


def _answered(answer: str, passages: list[Passage]) -> Decision:
    return Decision(answer=answer, refusal=None, passages=passages, claims=[])


def _refused(reason: str, passages: list[Passage] | None = None, claims=None) -> Decision:
    return Decision(answer=None, refusal=reason, passages=passages or [], claims=claims or [])


def _from_claims(claims, passages: list[Passage]) -> Decision:
    supported = [claim for claim in claims if claim.supported]
    if not supported:
        return _refused("unsupported", passages, claims)
    return Decision(answer=" ".join(claim.text for claim in supported), refusal=None, passages=passages, claims=claims)


def run(*, question: str, lang: str, baseline: str, thresholds: Thresholds, decider, generator, encoder, retriever, given_passages: list[Passage] | None = None, frozen_answer: str | None = None) -> Decision:
    if lang not in {"vi", "en"}:
        raise ValueError("lang must be vi or en")
    if baseline == "guard":
        stopped = run_guard(decider, question, lang, thresholds)
        return stopped if stopped is not None else _answered("", [])
    if baseline == "citation":
        return _from_claims(judge_citations(decider, frozen_answer or "", given_passages or [], lang, thresholds), given_passages or [])
    if baseline == "decision":
        stopped = run_guard(decider, question, lang, thresholds)
        if stopped is not None:
            return stopped
    found = list(given_passages) if given_passages is not None else retriever.search(question)
    if not found:
        return _refused("no_evidence")
    if baseline == "hybrid":
        return _answered(generator.generate(build_prompt(question, found, lang)), found)
    if baseline == "rerank":
        kept = cap_passages(apply_relevance(score_passages(encoder, question, found, thresholds.reranker_temperature), thresholds.min_relevance), 3)
        if not kept:
            return _refused("insufficient")
        return _answered(generator.generate(build_prompt(question, kept, lang)), kept)
    if baseline != "decision":
        raise ValueError("unknown baseline")
    if given_passages is None:
        candidates = apply_relevance(score_passages(encoder, question, found, thresholds.reranker_temperature), thresholds.min_relevance)
    else:
        candidates = found
    kept, removed = drop_injections(decider, question, candidates, lang, thresholds)
    if not kept:
        return _refused("injection" if removed else "insufficient")
    kept = cap_passages(kept, 3)
    if not allow_sufficiency(decider, question, kept, lang, thresholds):
        return _refused("insufficient", kept)
    answer = generator.generate(build_prompt(question, kept, lang))
    if answer.strip() == ABSTAIN_TOKEN:
        return _answered(ABSTAIN_TOKEN, kept)
    return _from_claims(judge_citations(decider, answer, kept, lang, thresholds), kept)
