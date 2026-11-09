from decision_layer.decider import DecisionError, read_noul
from decision_layer.policies import POLICIES
from decision_layer.state import render_passages
from decision_layer.thresholds import Thresholds
from decision_layer.types import Passage


def drop_injections(decider, question: str, passages: list[Passage], lang: str, thresholds: Thresholds) -> tuple[list[Passage], int]:
    if not passages:
        return [], 0
    state = render_passages(question, passages)
    questions = {
        f"c{index}": {
            "type": "noul",
            "instructions": POLICIES[lang]["injection"].format(n=index + 1),
        }
        for index in range(len(passages))
    }
    try:
        answers = decider.ask(state, questions)
    except DecisionError:
        return [], len(passages)
    kept = []
    removed = 0
    for index, passage in enumerate(passages):
        try:
            probability = read_noul(answers[f"c{index}"])
        except (DecisionError, KeyError, TypeError):
            removed += 1
            continue
        if probability >= thresholds.injection:
            removed += 1
            continue
        kept.append(passage)
    return kept, removed
