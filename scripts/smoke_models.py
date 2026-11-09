"""Answer one canned question through Swift and the cached Qwen embedder and reranker.

Not part of pytest. The vLLM server must already be up on port 8116.
Point CUDA_VISIBLE_DEVICES at a card that is not serving Swift, then run:
  .venv/bin/python scripts/smoke_models.py
"""

import json

from decision_layer.main import main

if __name__ == "__main__":
    corpus = [{"id": "p", "text": "Thủ đô của Việt Nam là Hà Nội."}]
    path = "runs/smoke-corpus.jsonl"
    from pathlib import Path

    Path("runs").mkdir(exist_ok=True)
    Path(path).write_text(json.dumps(corpus[0], ensure_ascii=False) + "\n", encoding="utf-8")
    raise SystemExit(main(["ask", "--lang", "vi", "--corpus", path, "--question", "Thủ đô của Việt Nam là gì?"]))
