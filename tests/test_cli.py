import os

import pytest

from decision_layer.main import main
from decision_layer.settings import load_settings


def test_settings_do_not_select_a_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.delenv("DEVICE", raising=False)
    settings = load_settings()
    assert settings.device == "cuda"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"
    assert settings.decision_model == "LiquidAI/d1-2B"
    assert settings.generator_base_url == "http://127.0.0.1:8116"
    assert settings.generator_model == "swift15-qwen38-27b"
    assert settings.embed_model == "Qwen/Qwen3-Embedding-4B"
    assert settings.reranker_model == "Qwen/Qwen3-Reranker-4B"


def test_bad_device_exits(monkeypatch, capsys):
    monkeypatch.setenv("DEVICE", "mps")
    with pytest.raises(SystemExit) as caught:
        load_settings()
    assert caught.value.code == 1
    assert "DEVICE must be cuda or cpu" in capsys.readouterr().err


def test_missing_suite_exits_before_writing_a_report(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THRESHOLDS", str(tmp_path / "missing.json"))
    out = tmp_path / "report.jsonl"
    code = main(["eval", "--suite", "v1", "--data", str(tmp_path / "absent"), "--out", str(out)])
    assert code == 1
    assert not out.exists()
    assert "uit_viquad2" in capsys.readouterr().err


def test_domain_short_file_exits(tmp_path):
    code = main(["eval", "--suite", "domain", "--domain", "tests/fixtures/domain.jsonl", "--out", str(tmp_path / "report.jsonl")])
    assert code == 1
    assert not (tmp_path / "report.jsonl").exists()


def test_swift_client_posts_one_chat_completion(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "Hà Nội"}}]}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return Response()

    import httpx

    monkeypatch.setattr(httpx, "post", fake_post)
    from decision_layer.models import load_generator

    text = load_generator("http://127.0.0.1:8116", "swift15-qwen38-27b").generate("prompt")
    assert text == "Hà Nội"
    assert captured["url"] == "http://127.0.0.1:8116/v1/chat/completions"
    assert captured["json"]["model"] == "swift15-qwen38-27b"
    assert captured["json"]["max_tokens"] == 512
    assert captured["json"]["temperature"] == 0
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["timeout"] == 120


def test_model_module_does_not_write_cuda_visible_devices():
    from pathlib import Path
    import decision_layer.models as models

    assert "CUDA_VISIBLE_DEVICES" not in Path(models.__file__).read_text(encoding="utf-8")
