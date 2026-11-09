from decision_layer.types import Passage


def render_passages(question: str, passages: list[Passage]) -> str:
    lines = [f"Question: {question}", ""]
    for index, passage in enumerate(passages, start=1):
        lines.extend([f"[{index}] {passage.id}", passage.text, ""])
    return "\n".join(lines).rstrip() + "\n"
