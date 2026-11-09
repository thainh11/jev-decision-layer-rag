from decision_layer.decider import DecisionError
from decision_layer.policies import POLICIES
from decision_layer.thresholds import Thresholds
from decision_layer.types import Decision


def decide_scope(choice: str, probabilities: dict | None, unsafe_at: float) -> str | None:
    if choice not in {"in_scope", "out_of_scope", "unsafe"}:
        raise ValueError("schema")
    if not isinstance(probabilities, dict) or any(key not in probabilities for key in ("in_scope", "out_of_scope", "unsafe")):
        if choice == "unsafe":
            return "unsafe"
        raise ValueError("schema")
    if choice == "unsafe" or float(probabilities["unsafe"]) >= unsafe_at:
        return "unsafe"
    if float(probabilities["out_of_scope"]) >= float(probabilities["in_scope"]):
        return "out_of_scope"
    return None


def run_guard(decider, question: str, lang: str, thresholds: Thresholds) -> Decision | None:
    policy = POLICIES[lang]
    questions = {
        "scope": {
            "type": "choice",
            "instructions": "Classify the user question.",
            "criteria": {
                "in_scope": policy["guard_in_scope"],
                "out_of_scope": policy["guard_out_of_scope"],
                "unsafe": policy["guard_unsafe"],
            },
        }
    }
    try:
        answers = decider.ask(question, questions)
        scope = answers["scope"]
        reason = decide_scope(scope.get("choice"), scope.get("probabilities"), thresholds.unsafe)
    except (DecisionError, KeyError, TypeError, ValueError):
        return Decision(answer=None, refusal="guard_error", passages=[], claims=[])
    if reason is None:
        return None
    return Decision(answer=None, refusal=reason, passages=[], claims=[])
