import os
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    decision_model: str
    generator_base_url: str
    generator_model: str
    embed_model: str
    reranker_model: str
    device: str
    thresholds: str
    domain_file: str


def load_settings() -> Settings:
    device = os.environ.get("DEVICE", "cuda")
    if device not in {"cuda", "cpu"}:
        print("DEVICE must be cuda or cpu", file=sys.stderr)
        raise SystemExit(1)
    return Settings(
        decision_model=os.environ.get("DECISION_MODEL", "LiquidAI/d1-2B"),
        generator_base_url=os.environ.get("GENERATOR_BASE_URL", "http://127.0.0.1:8116"),
        generator_model=os.environ.get("GENERATOR_MODEL", "swift15-qwen38-27b"),
        embed_model=os.environ.get("EMBED_MODEL", "Qwen/Qwen3-Embedding-4B"),
        reranker_model=os.environ.get("RERANKER_MODEL", "Qwen/Qwen3-Reranker-4B"),
        device=device,
        thresholds=os.environ.get("THRESHOLDS", "runs/default/thresholds.json"),
        domain_file=os.environ.get("DOMAIN_FILE", ""),
    )
