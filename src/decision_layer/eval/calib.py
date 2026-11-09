import json
import math

from decision_layer.thresholds import Thresholds, refuse_test_split


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    ez = math.exp(value)
    return ez / (1.0 + ez)


def _nll(logits: list[float], labels: list[int], temperature: float) -> float:
    total = 0.0
    for logit, label in zip(logits, labels):
        probability = min(max(_sigmoid(logit / temperature), 1e-12), 1.0 - 1e-12)
        total += -(label * math.log(probability) + (1 - label) * math.log(1.0 - probability))
    return total / len(logits)


def fit_reranker_temperature(logits: list[float], labels: list[int]) -> float:
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty and aligned")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must be 0 or 1")
    best_temperature = 1.0
    best_loss = _nll(logits, labels, 1.0)
    step = 1
    while step <= 100:
        temperature = round(0.05 * step, 2)
        loss = _nll(logits, labels, temperature)
        if loss < best_loss - 1e-12:
            best_temperature = temperature
            best_loss = loss
        step += 1
    return best_temperature


def write_temperature(path: str, temperature: float, split: str) -> None:
    refuse_test_split(split)
    thresholds = Thresholds(reranker_temperature=temperature)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(thresholds.model_dump(), handle)
