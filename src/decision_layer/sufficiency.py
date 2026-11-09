from decision_layer.decider import DecisionError, read_noul
from decision_layer.policies import POLICIES
from decision_layer.state import render_passages
from decision_layer.thresholds import Thresholds
from decision_layer.types import Passage


def _noul(decider, state: str, key: str, instruction: str) -> float:
    answers = decider.ask(state, {key: {"type": "noul", "instructions": instruction}})
    return read_noul(answers[key])


def allow_sufficiency(decider, question: str, passages: list[Passage], lang: str, thresholds: Thresholds) -> bool:
    state = render_passages(question, passages)
    low, high = thresholds.sufficiency_gray
    try:
        first = _noul(decider, state, "sufficient", POLICIES[lang]["sufficient"])
    except (DecisionError, KeyError, TypeError):
        return False
    if first < low:
        return False
    if first >= high:
        return True
    try:
        second = _noul(decider, state, "sufficient_strict", POLICIES[lang]["sufficient_strict"])
    except (DecisionError, KeyError, TypeError):
        return False
    return second >= thresholds.sufficiency
