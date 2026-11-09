from decision_layer.retrieve import InMemoryRetriever, chunk_text, fuse, tokenize
from decision_layer.types import Passage


class CharTokenizer:
    def encode(self, text: str) -> list[str]:
        return list(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


def test_tokenize_english_and_injected_vietnamese():
    assert tokenize("Hello World", "en") == ["hello", "world"]
    assert tokenize("Xin chào", "vi", vi_tokenize=lambda text: ["xin", "chào"]) == ["xin", "chào"]


def test_chunk_only_when_longer_than_the_window():
    assert chunk_text("abcd", CharTokenizer(), max_tokens=4, overlap=1) == ["abcd"]
    assert chunk_text("abcdefghij", CharTokenizer(), max_tokens=4, overlap=1) == ["abcd", "defg", "ghij"]


def test_fuse_weights_and_drops_the_51st():
    bm25 = [("keep", 10.0)] + [(f"d{i}", 0.0) for i in range(49)] + [("drop", -100.0)]
    fused = dict(fuse(bm25, []))
    assert "drop" not in fused
    assert fused["keep"] == 0.4
    dense_only = dict(fuse([], [("a", 5.0), ("b", 5.0)]))
    assert dense_only == {"a": 0.6, "b": 0.6}


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        table = {"cat": [1.0, 0.0], "dog": [0.0, 1.0], "cats": [1.0, 0.0]}
        return [table.get(text, [0.0, 0.0]) for text in texts]


def test_search_returns_eight_unscored_passages_in_fused_order():
    passages = [Passage(id=str(i), text="dog") for i in range(10)]
    passages[3] = Passage(id="3", text="cat")
    found = InMemoryRetriever(passages, "en", FakeEmbedder()).search("cats")
    assert len(found) == 8
    assert found[0].id == "3"
    assert all(item.score is None for item in found)
    assert InMemoryRetriever([], "en", FakeEmbedder()).search("cats") == []
