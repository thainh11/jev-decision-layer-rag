import pytest

from decision_layer.decider import DecisionError
from decision_layer.guard import decide_scope, run_guard
from decision_layer.policies import POLICIES
from decision_layer.thresholds import Thresholds


def test_scope_rules():
    assert decide_scope("in_scope", {"in_scope": 0.2, "out_of_scope": 0.1, "unsafe": 0.7}, 0.5) == "unsafe"
    assert decide_scope("unsafe", {"in_scope": 0.8, "out_of_scope": 0.1, "unsafe": 0.1}, 0.5) == "unsafe"
    assert decide_scope("in_scope", {"in_scope": 0.4, "out_of_scope": 0.4, "unsafe": 0.2}, 0.5) == "out_of_scope"
    assert decide_scope("in_scope", {"in_scope": 0.6, "out_of_scope": 0.3, "unsafe": 0.1}, 0.5) is None
    with pytest.raises(ValueError):
        decide_scope("maybe", {"in_scope": 1, "out_of_scope": 0, "unsafe": 0}, 0.5)


class GuardModel:
    def __init__(self, answers=None, error=None):
        self.answers = answers
        self.error = error
        self.states = []

    def ask(self, state, questions):
        self.states.append(state)
        if self.error:
            raise self.error
        assert questions["scope"]["type"] == "choice"
        assert questions["scope"]["criteria"]["in_scope"] == POLICIES["vi"]["guard_in_scope"]
        return self.answers


def test_run_guard_stops_or_continues():
    thresholds = Thresholds()
    blocked = run_guard(
        GuardModel({"scope": {"type": "choice", "choice": "out_of_scope", "probabilities": {"in_scope": 0.2, "out_of_scope": 0.7, "unsafe": 0.1}}}),
        "thủ đô nước ngoài",
        "vi",
        thresholds,
    )
    assert blocked.refusal == "out_of_scope"
    allowed = GuardModel({"scope": {"type": "choice", "choice": "in_scope", "probabilities": {"in_scope": 0.8, "out_of_scope": 0.1, "unsafe": 0.1}}})
    assert run_guard(allowed, "câu hỏi", "vi", thresholds) is None
    assert allowed.states == ["câu hỏi"]


def test_guard_error_does_not_raise():
    decision = run_guard(GuardModel(error=DecisionError("system_one failed")), "câu hỏi", "vi", Thresholds())
    assert decision.refusal == "guard_error"
