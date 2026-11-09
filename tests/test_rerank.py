import math

from decision_layer.rerank import apply_relevance, cap_passages, score_passages, to_probability
from decision_layer.types import Passage


def test_probability_leaves_unit_interval_unchanged_and_squashes_logits():
    assert to_probability(0.25, 100.0) == 0.25
    assert to_probability(0.0, 1.0) == 0.5
    assert to_probability(2.0, 1.0) == math.exp(2) / (1 + math.exp(2))


class FlakyEncoder:
    def score(self, pairs):
        if "bad" in pairs[0][1]:
            raise RuntimeError("boom")
        return [2.0]


def test_one_encoder_failure_scores_zero_and_does_not_drop_neighbors():
    passages = [Passage(id="a", text="good"), Passage(id="b", text="bad"), Passage(id="c", text="good")]
    scored = score_passages(FlakyEncoder(), "q", passages, 1.0)
    assert scored[1].score == 0.0
    assert scored[0].score == math.exp(2) / (1 + math.exp(2))
    assert scored[2].id == "c"


def test_relevance_filter_does_not_cap_at_three():
    passages = [Passage(id=str(i), text="t", score=0.9 - i * 0.01) for i in range(4)]
    passages.append(Passage(id="low", text="t", score=0.1))
    kept = apply_relevance(passages, 0.5)
    assert [item.id for item in kept] == ["0", "1", "2", "3"]
    assert [item.id for item in cap_passages(kept, 3)] == ["0", "1", "2"]
