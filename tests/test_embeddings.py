"""Integration tests: they load the real local model (downloaded once, ~130 MB).

Run with:  uv run pytest -m integration
"""

import math

import pytest

from insure_assist.embeddings import LocalEmbeddings

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def emb() -> LocalEmbeddings:
    return LocalEmbeddings("BAAI/bge-small-en-v1.5", cache_dir=".cache/models")


def cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def test_vector_size_matches_schema(emb: LocalEmbeddings) -> None:
    assert len(emb.embed_query("waiting period")) == 384


def test_related_passage_scores_higher(emb: LocalEmbeddings) -> None:
    q = emb.embed_query("What is the waiting period for maternity?")
    related, unrelated = emb.embed_documents(
        [
            "Maternity benefits are payable after a waiting period of 24 months.",
            "Ambulance charges are covered up to Rs 2,000 per hospitalisation.",
        ]
    )
    assert cos(q, related) > cos(q, unrelated) + 0.05


def test_batch_returns_one_vector_per_text(emb: LocalEmbeddings) -> None:
    vectors = emb.embed_documents([f"chunk {i}" for i in range(70)])  # more than one batch
    assert len(vectors) == 70
