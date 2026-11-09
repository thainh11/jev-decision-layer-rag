class DecisionError(Exception):
    pass


def read_noul(answer: dict) -> float:
    if not isinstance(answer, dict) or answer.get("type") != "noul":
        raise DecisionError("system_one failed")
    try:
        value = float(answer["noul"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DecisionError("system_one failed") from exc
    if not 0.0 <= value <= 1.0:
        raise DecisionError("system_one failed")
    return value


class SystemOneDecider:
    def __init__(self, model):
        self._model = model

    def ask(self, state: str, questions: dict[str, dict]) -> dict:
        try:
            result = self._model.system_one(state, questions, set_size=len(questions))
        except Exception as exc:
            raise DecisionError("system_one failed") from exc
        if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
            raise DecisionError("system_one failed")
        return result["answers"]
