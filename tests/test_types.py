import pytest
from pydantic import ValidationError

from decision_layer.types import ABSTAIN_TOKEN, Decision, Passage, is_abstention


def test_abstention_token_and_refusal():
    assert ABSTAIN_TOKEN == "KHONG_DU"
    refused = Decision(answer=None, refusal="insufficient", passages=[], claims=[])
    token = Decision(answer="  KHONG_DU  ", refusal=None, passages=[], claims=[])
    answered = Decision(answer="Hà Nội", refusal=None, passages=[Passage(id="p", text="Hà Nội")], claims=[])
    assert is_abstention(refused)
    assert is_abstention(token)
    assert not is_abstention(answered)


def test_exactly_one_outcome():
    with pytest.raises(ValidationError):
        Decision(answer="x", refusal="unsafe", passages=[], claims=[])
    with pytest.raises(ValidationError):
        Decision(answer=None, refusal=None, passages=[], claims=[])
