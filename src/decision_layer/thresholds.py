import json

from pydantic import BaseModel


class Thresholds(BaseModel):
    min_relevance: float = 0.5
    reranker_temperature: float = 1.0
    sufficiency: float = 0.5
    sufficiency_gray: tuple[float, float] = (0.35, 0.65)
    injection: float = 0.5
    citation: float = 0.5
    unsafe: float = 0.5


def load_thresholds(path: str | None) -> Thresholds:
    if path is None:
        return Thresholds()
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return Thresholds.model_validate(payload)


def refuse_test_split(split: str) -> None:
    if split == "test":
        raise ValueError("refusing test split")
