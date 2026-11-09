from decision_layer.citation import BATCH, judge_citations, split_claims
from decision_layer.decider import DecisionError
from decision_layer.generate import MAX_NEW_TOKENS, build_prompt
from decision_layer.thresholds import Thresholds
from decision_layer.types import Passage


def test_prompt_contains_only_supplied_passages_and_the_token():
    assert MAX_NEW_TOKENS == 512
    prompt = build_prompt("câu hỏi", [Passage(id="p", text="Hà Nội")], "vi")
    assert "Hà Nội" in prompt
    assert "KHONG_DU" in prompt
    assert "đoạn bị loại" not in prompt


def test_split_claims_on_sentence_marks():
    assert split_claims("Một. Hai!") == ["Một.", "Hai!"]
    assert split_claims("KHONG_DU") == ["KHONG_DU"]


class PairDecider:
    def __init__(self, values, fail_at=None):
        self.values = values
        self.fail_at = fail_at
        self.sizes = []

    def ask(self, state, questions):
        self.sizes.append(len(questions))
        if self.fail_at is not None and len(self.sizes) == self.fail_at:
            raise DecisionError("system_one failed")
        return {key: {"type": "noul", "noul": self.values[key]} for key in questions}


def test_keeps_the_passage_with_the_highest_supporting_probability():
    passages = [Passage(id="a", text="A"), Passage(id="b", text="B")]
    decider = PairDecider({"p0_0": 0.4, "p0_1": 0.8, "p1_0": 0.2, "p1_1": 0.1})
    claims = judge_citations(decider, "Đúng. Sai.", passages, "vi", Thresholds())
    assert claims[0].supported and claims[0].passage_id == "b" and claims[0].probability == 0.8
    assert not claims[1].supported and claims[1].probability == 0.2
    assert decider.sizes == [4]


def test_batches_at_sixteen_and_a_failed_batch_has_no_probability():
    assert BATCH == 16
    text = " ".join(f"Câu {i}." for i in range(17))
    values = {f"p{i}_0": 0.9 for i in range(17)}
    claims = judge_citations(PairDecider(values, fail_at=2), text, [Passage(id="a", text="A")], "en", Thresholds())
    assert len(claims) == 17
    assert claims[0].supported
    assert claims[16].supported is False and claims[16].probability is None
