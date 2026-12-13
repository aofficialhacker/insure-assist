"""Cross-encoder reranking: score each (question, chunk) pair together.

Embeddings encode the question and each chunk separately, then compare the two vectors.
A cross-encoder reads question + chunk in one pass, so it can tell "ambulance charges are
covered up to Rs 2,000" (answers the question) from a non-payable list that merely repeats
"AMBULANCE COLLAR". It is too slow to run on every chunk, so it only reorders the top
candidates from hybrid search.
"""

from functools import lru_cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from insure_assist.config import get_settings


class LocalReranker:
    """A small cross-encoder on CPU through fastembed (ONNX)."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)

    def score(self, question: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the question; higher is better (not a probability)."""
        return list(self._model.rerank(question, texts))


@lru_cache
def get_reranker() -> LocalReranker:
    s = get_settings()
    # Bedrock offers managed rerank models (Amazon Rerank, Cohere Rerank); a Bedrock-backed
    # class with the same score() method can be added behind RERANK_PROVIDER once access opens.
    return LocalReranker(s.local_rerank_model, cache_dir=s.model_cache_dir)
