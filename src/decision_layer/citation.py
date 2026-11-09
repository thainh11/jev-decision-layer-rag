import re

from decision_layer.decider import DecisionError, read_noul
from decision_layer.policies import POLICIES
from decision_layer.state import render_passages
from decision_layer.thresholds import Thresholds
from decision_layer.types import Claim, Passage

BATCH = 16
_SENTENCE = re.compile(r"[^.!?…]+[.!?…]+|[^.!?…]+$")


def split_claims(answer: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.findall(answer.strip()) if part.strip()]


def judge_citations(decider, answer: str, passages: list[Passage], lang: str, thresholds: Thresholds) -> list[Claim]:
    claims = split_claims(answer)
    if not claims or not passages:
        return [Claim(text=text, supported=False, probability=None, passage_id=None) for text in claims]
    state = render_passages(answer, passages)
    pairs = [(claim_index, passage_index) for claim_index in range(len(claims)) for passage_index in range(len(passages))]
    scores: dict[tuple[int, int], float | None] = {}
    for start in range(0, len(pairs), BATCH):
        chunk = pairs[start : start + BATCH]
        questions = {
            f"p{claim_index}_{passage_index}": {
                "type": "noul",
                "instructions": POLICIES[lang]["citation"].format(n=passage_index + 1, claim=claims[claim_index]),
            }
            for claim_index, passage_index in chunk
        }
        try:
            answers = decider.ask(state, questions)
        except DecisionError:
            for pair in chunk:
                scores[pair] = None
            continue
        for claim_index, passage_index in chunk:
            try:
                scores[(claim_index, passage_index)] = read_noul(answers[f"p{claim_index}_{passage_index}"])
            except (DecisionError, KeyError, TypeError):
                scores[(claim_index, passage_index)] = None
    judged = []
    for claim_index, text in enumerate(claims):
        candidates = []
        for passage_index, passage in enumerate(passages):
            probability = scores.get((claim_index, passage_index))
            if probability is not None and probability >= thresholds.citation:
                candidates.append((probability, passage.id))
        known = [scores[(claim_index, passage_index)] for passage_index in range(len(passages)) if scores.get((claim_index, passage_index)) is not None]
        if not candidates:
            judged.append(Claim(text=text, supported=False, probability=max(known) if known else None, passage_id=None))
            continue
        probability, passage_id = max(candidates)
        judged.append(Claim(text=text, supported=True, probability=probability, passage_id=passage_id))
    return judged
