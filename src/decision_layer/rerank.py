import math

from decision_layer.types import Passage


def to_probability(raw: float, temperature: float) -> float:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if 0.0 < raw <= 1.0:
        return raw
    z = raw / temperature
    if z > 20:
        return 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def score_passages(encoder, question: str, passages: list[Passage], temperature: float) -> list[Passage]:
    scored = []
    for passage in passages:
        try:
            raw = float(encoder.score([(question, passage.text)])[0])
            probability = to_probability(raw, temperature)
        except Exception:
            probability = 0.0
        scored.append(passage.model_copy(update={"score": probability}))
    return scored


def _rank(passages: list[Passage]) -> list[Passage]:
    return sorted(passages, key=lambda passage: (-(passage.score if passage.score is not None else -1.0), passage.id))


def apply_relevance(passages: list[Passage], min_relevance: float) -> list[Passage]:
    kept = [passage for passage in passages if passage.score is not None and passage.score >= min_relevance]
    return _rank(kept)


def cap_passages(passages: list[Passage], limit: int = 3) -> list[Passage]:
    return _rank(passages)[:limit]
