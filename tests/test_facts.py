"""Unit tests for the quote check that guards LLM-extracted facts. No model or database."""

from insure_assist.facts import FACTS, check_quote

SOURCE = (
    "Waiting Periods Initial Waiting Period: 30 days Specified Disease/Procedure Waiting "
    "Period: 24 months Pre-existing Diseases Waiting Period: 36 months"
)


def test_exact_quote_passes() -> None:
    assert check_quote("Pre-existing Diseases Waiting Period: 36 months", SOURCE) is None


def test_quote_check_ignores_case_spacing_and_punctuation() -> None:
    assert check_quote("pre existing diseases waiting period 36 months", SOURCE) is None


def test_invented_quote_is_flagged() -> None:
    assert check_quote("Pre-existing Diseases Waiting Period: 48 months", SOURCE) == (
        "quote not found in the cited source"
    )


def test_tiny_quote_is_flagged() -> None:
    assert check_quote("36", SOURCE) == "quote too short to check"


def test_numeric_facts_have_units() -> None:
    assert FACTS["ped_waiting"].unit == "months"
    assert FACTS["initial_waiting"].unit == "days"
    assert FACTS["room_rent"].unit is None
