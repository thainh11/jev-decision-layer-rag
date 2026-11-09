from decision_layer.policies import POLICIES
from decision_layer.state import render_passages
from decision_layer.types import Passage

MAX_NEW_TOKENS = 512


def build_prompt(question: str, passages: list[Passage], lang: str) -> str:
    return render_passages(question, passages) + "\n" + POLICIES[lang]["generate"]
