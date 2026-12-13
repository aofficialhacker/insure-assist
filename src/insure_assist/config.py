"""Application settings, loaded once from environment variables and the .env file.

Every module reads config through get_settings(), never os.environ directly, so all settings
are validated in one place at startup instead of failing halfway through a request.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Vector sizes each embedding model can produce. The pgvector column must match.
KNOWN_EMBED_DIMENSIONS: dict[str, set[int]] = {
    "BAAI/bge-small-en-v1.5": {384},
    "amazon.titan-embed-text-v2:0": {256, 512, 1024},
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: SecretStr

    # AWS: in ECS/Lambda there is no profile; credentials come from the task/function IAM role
    aws_profile: str | None = None
    aws_region: str = "ap-south-1"

    # Providers
    llm_provider: Literal["google", "bedrock"] = "google"
    embed_provider: Literal["local", "bedrock"] = "local"

    # Bedrock (target)
    bedrock_chat_model_id: str = "global.anthropic.claude-haiku-5-5"
    bedrock_embed_model_id: str = "amazon.titan-embed-text-v2:0"

    # Google (stand-in chat model)
    google_api_key: SecretStr | None = None
    # Name the exact model: "gemini-2.5-flash" became an alias Google serves with
    # gemini-3.5-flash-lite, so an alias can silently change the model under you.
    google_chat_model: str = "gemini-3.5-flash-lite"

    # Local (stand-in embedding model); downloaded once into model_cache_dir (git-ignored)
    local_embed_model: str = "BAAI/bge-small-en-v1.5"
    model_cache_dir: str = ".cache/models"

    embed_dimensions: int = Field(default=384, gt=0)

    # Answer generation. Prices are USD per 1M tokens (input / output) for the chat model in use;
    # check the provider's current list. gemini-3.5-flash-lite 0.30 / 2.50, Haiku 5.5 0.10 / 0.50
    chat_price_input_per_mtok: float = Field(default=0.30, ge=0)
    chat_price_output_per_mtok: float = Field(default=2.50, ge=0)
    llm_timeout_seconds: float = Field(default=30, gt=0)
    # Client-side pacing, kept below the provider's limit (Gemini free tier: 15 requests/minute;
    # raise it on a paid tier or on Bedrock once quotas are known)
    llm_requests_per_minute: float = Field(default=12, gt=0)
    llm_burst: int = Field(default=4, ge=1)  # calls allowed back to back (one agent turn)

    # Retrieval: hybrid search fetches rerank_candidates chunks, the reranker keeps the best top_k
    local_rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=20, ge=1, le=100)
    top_k: int = Field(default=5, ge=1, le=20)

    # Chunking (characters). bge-small reads at most 512 tokens (~2,000 chars), so stay well under.
    chunk_size: int = Field(default=1200, ge=200, le=2000)
    chunk_overlap: int = Field(default=150, ge=0)

    @property
    def embed_model_name(self) -> str:
        """The embedding model actually in use, whichever provider is selected."""
        if self.embed_provider == "bedrock":
            return self.bedrock_embed_model_id
        return self.local_embed_model

    @property
    def chat_model_name(self) -> str:
        if self.llm_provider == "bedrock":
            return self.bedrock_chat_model_id
        return self.google_chat_model

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.llm_provider == "google" and not self.google_api_key:
            raise ValueError("LLM_PROVIDER=google needs GOOGLE_API_KEY in .env")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

        allowed = KNOWN_EMBED_DIMENSIONS.get(self.embed_model_name)
        if allowed and self.embed_dimensions not in allowed:
            raise ValueError(
                f"EMBED_DIMENSIONS={self.embed_dimensions} does not fit {self.embed_model_name}; "
                f"allowed: {sorted(allowed)}"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from env / .env
