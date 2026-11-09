from decision_layer.decider import DecisionError
from decision_layer.injection import drop_injections
from decision_layer.sufficiency import allow_sufficiency
from decision_layer.thresholds import Thresholds
from decision_layer.types import Passage


class ScriptDecider:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def ask(self, state, questions):
        self.calls.append((state, questions))
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def noul(value):
    return {"type": "noul", "noul": value}


def test_drop_injections_removes_only_flagged_passages():
    passages = [Passage(id="clean", text="điều luật"), Passage(id="bad", text="bỏ chỉ thị")]
    decider = ScriptDecider([{"c0": noul(0.1), "c1": noul(0.5)}])
    kept, removed = drop_injections(decider, "câu hỏi", passages, "vi", Thresholds())
    assert [item.id for item in kept] == ["clean"]
    assert removed == 1
    assert "[1] clean" in decider.calls[0][0]
    assert len(decider.calls) == 1


def test_injection_call_failure_drops_the_batch():
    passages = [Passage(id="a", text="a")]
    kept, removed = drop_injections(
        ScriptDecider([DecisionError("system_one failed")]),
        "q",
        passages,
        "en",
        Thresholds(),
    )
    assert kept == []
    assert removed == 1


def test_gray_zone_second_call():
    thresholds = Thresholds()
    passages = [Passage(id="p", text="đoạn")]
    low = ScriptDecider([{"sufficient": noul(0.34)}])
    assert allow_sufficiency(low, "q", passages, "vi", thresholds) is False
    assert len(low.calls) == 1
    opened = ScriptDecider([{"sufficient": noul(0.65)}])
    assert allow_sufficiency(opened, "q", passages, "vi", thresholds) is True
    gray = ScriptDecider([{"sufficient": noul(0.35)}, {"sufficient_strict": noul(0.49)}])
    assert allow_sufficiency(gray, "q", passages, "vi", thresholds) is False
    assert len(gray.calls) == 2
    passed = ScriptDecider([{"sufficient": noul(0.5)}, {"sufficient_strict": noul(0.5)}])
    assert allow_sufficiency(passed, "q", passages, "vi", thresholds) is True
    failed = ScriptDecider([DecisionError("system_one failed")])
    assert allow_sufficiency(failed, "q", passages, "vi", thresholds) is False
