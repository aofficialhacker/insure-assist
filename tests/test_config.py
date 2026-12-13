"""Unit tests for Settings validation. They never read .env, so they run anywhere (CI included)."""

import pytest
from pydantic import ValidationError

from insure_assist.config import Settings

BASE = {"database_url": "postgresql://u:p@localhost:5432/db", "google_api_key": "test-key"}


def make(**overrides: object) -> Settings:
    return Settings(_env_file=None, **{**BASE, **overrides})  # type: ignore[arg-type]


def test_defaults_use_stand_in_providers() -> None:
    s = make()
    assert s.llm_provider == "google"
    assert s.embed_model_name == "BAAI/bge-small-en-v1.5"
    assert s.embed_dimensions == 384


def test_google_provider_requires_api_key() -> None:
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
        make(google_api_key=None)


def test_bedrock_chat_does_not_need_google_key() -> None:
    s = make(llm_provider="bedrock", google_api_key=None)
    assert s.chat_model_name == "global.anthropic.claude-haiku-5-5"


def test_dimensions_must_match_embedding_model() -> None:
    with pytest.raises(ValidationError, match="does not fit"):
        make(embed_dimensions=1024)  # bge-small only produces 384


def test_titan_accepts_1024() -> None:
    s = make(embed_provider="bedrock", embed_dimensions=1024)
    assert s.embed_model_name == "amazon.titan-embed-text-v2:0"


def test_secrets_are_masked_when_printed() -> None:
    s = make()
    assert "p@localhost" not in repr(s)
    assert "test-key" not in repr(s)
