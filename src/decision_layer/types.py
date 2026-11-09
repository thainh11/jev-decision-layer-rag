from typing import Literal

from pydantic import BaseModel, model_validator

Refusal = Literal[
    "unsafe",
    "out_of_scope",
    "insufficient",
    "injection",
    "guard_error",
    "no_evidence",
    "unsupported",
]

ABSTAIN_TOKEN = "KHONG_DU"


class Passage(BaseModel):
    id: str
    text: str
    score: float | None = None
    title: str = ""


class Claim(BaseModel):
    text: str
    supported: bool
    probability: float | None
    passage_id: str | None


class Decision(BaseModel):
    answer: str | None
    refusal: Refusal | None
    passages: list[Passage]
    claims: list[Claim]

    @model_validator(mode="after")
    def one_outcome(self):
        if (self.answer is None) == (self.refusal is None):
            raise ValueError("exactly one of answer and refusal")
        return self


def is_abstention(decision: Decision) -> bool:
    if decision.refusal is not None:
        return True
    return decision.answer is not None and decision.answer.strip() == ABSTAIN_TOKEN
