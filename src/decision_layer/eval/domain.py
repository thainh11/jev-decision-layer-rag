import json

LABELS = {"answerable", "near_miss", "out_of_scope", "query_injection", "chunk_injection"}


def validate_domain(path: str | None) -> str:
    if not path:
        return "missing"
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    found = {row["label"] for row in rows}
    if len(rows) < 150 or found != LABELS:
        return "short"
    return "ready"
