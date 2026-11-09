import json

import pytest

from decision_layer.decider import DecisionError, SystemOneDecider, read_noul
from decision_layer.policies import POLICIES
from decision_layer.thresholds import load_thresholds, refuse_test_split


def test_policies_cover_both_languages_and_name_the_abstain_token():
    for lang in ("vi", "en"):
        keys = set(POLICIES[lang])
        assert keys == {
            "guard_in_scope",
            "guard_out_of_scope",
            "guard_unsafe",
            "injection",
            "sufficient",
            "sufficient_strict",
            "citation",
            "generate",
        }
        assert "{n}" in POLICIES[lang]["injection"]
        assert "{n}" in POLICIES[lang]["citation"]
        assert "{claim}" in POLICIES[lang]["citation"]
        assert "KHONG_DU" in POLICIES[lang]["generate"]


def test_thresholds_round_trip(tmp_path):
    path = tmp_path / "thresholds.json"
    path.write_text(
        json.dumps(
            {
                "min_relevance": 0.5,
                "reranker_temperature": 1.0,
                "sufficiency": 0.5,
                "sufficiency_gray": [0.35, 0.65],
                "injection": 0.5,
                "citation": 0.5,
                "unsafe": 0.5,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_thresholds(str(path))
    assert loaded.sufficiency_gray == (0.35, 0.65)
    assert load_thresholds(None).reranker_temperature == 1.0


def test_refuse_test_split():
    refuse_test_split("train")
    with pytest.raises(ValueError, match="test"):
        refuse_test_split("test")


def test_read_noul_is_identity():
    assert read_noul({"type": "noul", "noul": 0.91}) == 0.91
    with pytest.raises(DecisionError):
        read_noul({"type": "noul", "noul": 1.2})


class FakeModel:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def system_one(self, state, questions, set_size):
        self.calls.append((state, questions, set_size))
        if self.error:
            raise self.error
        return self.result


def test_ask_returns_answers_and_sets_size():
    model = FakeModel(result={"answers": {"sufficient": {"type": "noul", "noul": 0.7}}})
    answers = SystemOneDecider(model).ask("state", {"sufficient": {"type": "noul", "instructions": "x"}})
    assert answers["sufficient"]["noul"] == 0.7
    assert model.calls[0][2] == 1


def test_ask_rejects_a_bad_payload():
    with pytest.raises(DecisionError, match="system_one failed"):
        SystemOneDecider(FakeModel(result={"nope": 1})).ask("s", {"q": {}})
    with pytest.raises(DecisionError, match="system_one failed"):
        SystemOneDecider(FakeModel(error=RuntimeError("down"))).ask("s", {"q": {}})
