from decision_layer.decider import SystemOneDecider
from decision_layer.generate import MAX_NEW_TOKENS


def load_decision_model(model_name: str, device: str):
    import torch
    from transformers import AutoModel

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True, dtype=dtype)
    return model.to(device)


def load_decider(model_name: str, device: str) -> SystemOneDecider:
    return SystemOneDecider(load_decision_model(model_name, device))


def _use_local_cache() -> None:
    import os

    os.environ.setdefault("HF_HOME", "/raid1/caches")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/raid1/caches/hub")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def load_embedder(model_name: str, device: str):
    _use_local_cache()
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)

    class Embedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return model.encode(texts, normalize_embeddings=True).tolist()

    return Embedder()


def load_encoder(model_name: str, device: str):
    _use_local_cache()
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device=device, trust_remote_code=True)

    class Encoder:
        def score(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [float(score) for score in model.predict(pairs)]

    return Encoder()


def load_generator(base_url: str, model_name: str):
    import httpx

    from decision_layer.pipeline import GenerateError

    class Generator:
        def generate(self, prompt: str) -> str:
            response = httpx.post(
                f"{base_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": MAX_NEW_TOKENS,
                    "temperature": 0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=120,
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"].get("content") or ""
            if not content.strip():
                raise GenerateError("empty generation")
            return content

    return Generator()
