"""Unit tests for prompt formatting and citation checks. No model calls."""

from insure_assist.answer import GroundedAnswer, check_citations, format_sources
from insure_assist.search import Hit


def hit(page: int) -> Hit:
    return Hit(1, "care", "care-supreme", "wording", page, f"text on page {page}", 1.0)


def test_format_sources_numbers_and_labels_each_chunk() -> None:
    text = format_sources([hit(11), hit(16)], name=lambda i, p: "Care Health Insurance Supreme")
    assert text.startswith("[1] (Care Health Insurance Supreme, wording, page 11)\ntext on page 11")
    assert "[2] (Care Health Insurance Supreme, wording, page 16)" in text


def test_valid_citations_pass_cleanly() -> None:
    parsed = GroundedAnswer(found=True, answer="Road ambulance is covered [1].", cited_sources=[1])
    assert check_citations(parsed, n_sources=5) == ([1], [])


def test_citations_in_text_count_even_if_list_is_incomplete() -> None:
    parsed = GroundedAnswer(found=True, answer="Covered [1], up to SI [3].", cited_sources=[1])
    cited, warnings = check_citations(parsed, n_sources=5)
    assert cited == [1, 3]
    assert warnings == []


def test_out_of_range_citation_is_dropped_and_reported() -> None:
    parsed = GroundedAnswer(found=True, answer="Covered [7].", cited_sources=[7])
    cited, warnings = check_citations(parsed, n_sources=5)
    assert cited == []
    assert any("do not exist" in w for w in warnings)
    assert any("cited no valid source" in w for w in warnings)


def test_not_found_without_citations_is_fine() -> None:
    parsed = GroundedAnswer(found=False, answer="Not in the sources.", cited_sources=[])
    assert check_citations(parsed, n_sources=5) == ([], [])
