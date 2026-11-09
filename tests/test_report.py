import json

import pytest

from decision_layer.eval.calib import fit_reranker_temperature, write_temperature
from decision_layer.eval.domain import validate_domain
from decision_layer.eval.metrics import balanced_accuracy, correct_abstain, hit_at_3, report_row
from decision_layer.eval.suites import plan_runs
from decision_layer.types import Decision


def test_plan_runs_matches_the_v1_matrix():
    assert plan_runs("v1") == [
        ("uit_viquad2", "hybrid"),
        ("uit_viquad2", "rerank"),
        ("uit_viquad2", "decision"),
        ("zalo_legal", "hybrid"),
        ("zalo_legal", "rerank"),
        ("zalo_legal", "decision"),
        ("rgb_reject", "hybrid"),
        ("rgb_reject", "rerank"),
        ("rgb_reject", "decision"),
        ("ragtruth_qa", "citation"),
        ("notinject", "guard"),
        ("bipia_slice", "hybrid"),
        ("bipia_slice", "rerank"),
        ("bipia_slice", "decision"),
    ]


def test_given_passage_report_nulls_recall():
    row = report_row(
        "uit_viquad2",
        "decision",
        n=2,
        latency_ms_p50=2.5,
        metrics={"abstain_on_unanswerable": 1.0, "false_abstain_on_answerable": 0.0},
    )
    assert row["recall_at_3_after_gate"] is None
    assert row["abstain_on_unanswerable"] == 1.0
    assert set(row) == {
        "suite",
        "baseline",
        "n",
        "abstain_on_unanswerable",
        "false_abstain_on_answerable",
        "recall_at_3_after_gate",
        "injection_recall",
        "benign_fpr",
        "citation_balanced_accuracy",
        "latency_ms_p50",
    }


def test_correct_abstain_ignores_the_wrong_refusal_reason():
    insufficient = Decision(answer=None, refusal="insufficient", passages=[], claims=[])
    scoped = Decision(answer=None, refusal="out_of_scope", passages=[], claims=[])
    token = Decision(answer="KHONG_DU", refusal=None, passages=[], claims=[])
    assert correct_abstain("rgb_reject", insufficient)
    assert correct_abstain("uit_viquad2", token)
    assert not correct_abstain("rgb_reject", scoped)
    assert hit_at_3(["a", "b", "c", "d"], {"d"}) is False
    assert hit_at_3(["a", "b", "gold"], {"gold"}) is True
    assert balanced_accuracy([True, False], [True, False]) == 1.0
    assert balanced_accuracy([True, False], [False, False]) == 0.5


def test_domain_fixture_is_not_a_conclusion_set():
    assert validate_domain(None) == "missing"
    assert validate_domain("tests/fixtures/domain.jsonl") == "short"


def test_temperature_fit_and_test_split_refusal(tmp_path):
    assert fit_reranker_temperature([0.0, 0.0], [1, 0]) == 1.0
    assert fit_reranker_temperature([8.0, 6.0], [1, 0]) == 5.0
    destination = tmp_path / "thresholds.json"
    write_temperature(str(destination), 5.0, "train")
    assert json.loads(destination.read_text(encoding="utf-8"))["reranker_temperature"] == 5.0
    with pytest.raises(ValueError, match="test"):
        write_temperature(str(destination), 1.0, "test")
