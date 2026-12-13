"""Integration test: the real cross-encoder (downloaded once, ~80 MB).

Run with:  uv run pytest -m integration
"""

import pytest

from insure_assist.rerank import LocalReranker

pytestmark = pytest.mark.integration


def test_reranker_prefers_the_answer_over_a_keyword_heavy_list() -> None:
    reranker = LocalReranker("Xenova/ms-marco-MiniLM-L-6-v2", cache_dir=".cache/models")
    answer = (
        "Road Ambulance: The Company will pay the expenses incurred on an ambulance for "
        "transporting the Insured Person to a hospital, up to Rs 2,000 per hospitalisation."
    )
    keyword_list = "49 AMBULANCE COLLAR 50 AMBULANCE EQUIPMENT 51 ABDOMINAL BINDER 52 CHARGES"
    scores = reranker.score("Are ambulance charges covered?", [keyword_list, answer])
    assert scores[1] > scores[0]
