import numpy as np
from rank_bm25 import BM25Okapi

from decision_layer.types import Passage


def tokenize(text: str, lang: str, vi_tokenize=None) -> list[str]:
    if lang == "vi":
        if vi_tokenize is None:
            from underthesea import word_tokenize as vi_tokenize
        return [token for token in vi_tokenize(text) if token.strip()]
    if lang != "en":
        raise ValueError("lang must be vi or en")
    return text.lower().split()


def chunk_text(text: str, tokenizer, max_tokens: int = 700, overlap: int = 100) -> list[str]:
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_tokens:
        return [text]
    step = max_tokens - overlap
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunks.append(tokenizer.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += step
    return chunks


def _top(pairs: list[tuple[str, float]], limit: int = 50) -> list[tuple[str, float]]:
    return sorted(pairs, key=lambda item: (-item[1], item[0]))[:limit]


def _minmax(pairs: list[tuple[str, float]]) -> dict[str, float]:
    if not pairs:
        return {}
    values = [score for _, score in pairs]
    low, high = min(values), max(values)
    if high == low:
        return {doc_id: 1.0 for doc_id, _ in pairs}
    return {doc_id: (score - low) / (high - low) for doc_id, score in pairs}


def fuse(bm25: list[tuple[str, float]], dense: list[tuple[str, float]]) -> list[tuple[str, float]]:
    bm25_norm = _minmax(_top(bm25))
    dense_norm = _minmax(_top(dense))
    scores = []
    for doc_id in sorted(set(bm25_norm) | set(dense_norm)):
        scores.append((doc_id, 0.4 * bm25_norm.get(doc_id, 0.0) + 0.6 * dense_norm.get(doc_id, 0.0)))
    return sorted(scores, key=lambda item: (-item[1], item[0]))


def _cosine_top(query: list[float], matrix: np.ndarray, ids: list[str]) -> list[tuple[str, float]]:
    query_norm = np.linalg.norm(query)
    row_norms = np.linalg.norm(matrix, axis=1)
    denom = row_norms * query_norm
    dots = matrix @ np.asarray(query, dtype=float)
    sims = np.divide(dots, denom, out=np.zeros(len(ids)), where=denom > 0)
    return list(zip(ids, sims.tolist()))


class InMemoryRetriever:
    def __init__(self, passages: list[Passage], lang: str, embedder, tokenize_fn=tokenize):
        self.passages = passages
        self.lang = lang
        self.embedder = embedder
        self.tokenize_fn = tokenize_fn
        docs = [tokenize_fn(passage.text, lang) for passage in passages]
        self._bm25 = BM25Okapi(docs) if docs else None
        self._ids = [passage.id for passage in passages]
        self._by_id = {passage.id: passage for passage in passages}
        vectors = embedder.embed([passage.text for passage in passages]) if passages else []
        self._matrix = np.asarray(vectors, dtype=float) if vectors else np.zeros((0, 1))

    def search(self, question: str) -> list[Passage]:
        if not self.passages:
            return []
        bm25_scores = self._bm25.get_scores(self.tokenize_fn(question, self.lang)).tolist()
        bm25 = list(zip(self._ids, bm25_scores))
        query_vector = self.embedder.embed([question])[0]
        dense = _cosine_top(query_vector, self._matrix, self._ids)
        ordered = [doc_id for doc_id, _ in fuse(bm25, dense)[:8]]
        return [self._by_id[doc_id].model_copy(update={"score": None}) for doc_id in ordered]
