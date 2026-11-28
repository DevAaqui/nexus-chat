"""Application settings, loaded from environment variables (and an optional `.env`)."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ProviderName = Literal["anthropic", "openai", "ollama", "fake"]
EmbeddingProviderName = Literal["hashing", "openai", "ollama", "sentence-transformers"]


class Settings(BaseSettings):
    """All runtime configuration. Every field maps to an upper-case env var."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider -----------------------------------------------------
    llm_provider: ProviderName = "fake"

    anthropic_api_key: str | None = None
    anthropic_chat_model: str = "claude-sonnet-5-5"
    anthropic_fast_model: str = "claude-haiku-5-5"
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    anthropic_refusal_fallback: bool = True

    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-4o-mini"
    openai_fast_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "llama3.2"
    ollama_fast_model: str = "llama3.2"

    fake_stream_delay_s: float = 0.015

    max_output_tokens: int = 16000
    max_tool_iterations: int = 6
    request_timeout_s: float = 120.0

    # --- Embeddings / RAG -------------------------------------------------
    embedding_provider: EmbeddingProviderName = "hashing"
    hashing_embedding_dim: int = 512
    openai_embedding_model: str = "text-embedding-3-small"
    ollama_embedding_model: str = "nomic-embed-text"
    sentence_transformers_model: str = "all-MiniLM-L6-v2"
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 50
    rag_top_k: int = 4
    rag_min_score: float = 0.05

    # --- Memory -----------------------------------------------------------
    context_token_budget: int = 6000
    memory_min_recent_messages: int = 4

    # --- Guardrails -------------------------------------------------------
    max_input_chars: int = 16000
    max_upload_mb: float = 10.0
    max_image_mb: float = 5.0
    max_images_per_message: int = 4
    rate_limit_per_minute: int = 30
    rate_limit_burst: int = 10

    # --- Infra ------------------------------------------------------------
    database_url: str = "sqlite:///./data/nexus.db"
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["http://localhost:3000"])
    log_level: str = "INFO"
    model_pricing_json: str | None = None

    @field_validator(
        "anthropic_api_key", "openai_api_key", "openai_base_url", "model_pricing_json", mode="before"
    )
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        """Treat `KEY=` lines in .env files as unset."""
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            if value.strip().startswith("["):
                return json.loads(value)
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @property
    def pricing_overrides(self) -> dict[str, tuple[float, float]]:
        """Parse `MODEL_PRICING_JSON` (`{"model": [input_per_mtok, output_per_mtok]}`)."""
        if not self.model_pricing_json:
            return {}
        raw = json.loads(self.model_pricing_json)
        return {model: (float(p[0]), float(p[1])) for model, p in raw.items()}

    @property
    def chat_model(self) -> str:
        """The model name used for chat turns by the active provider."""
        return {
            "anthropic": self.anthropic_chat_model,
            "openai": self.openai_chat_model,
            "ollama": self.ollama_chat_model,
            "fake": "fake-chat",
        }[self.llm_provider]

    @property
    def fast_model(self) -> str:
        """The cheaper model used for titles and summaries by the active provider."""
        return {
            "anthropic": self.anthropic_fast_model,
            "openai": self.openai_fast_model,
            "ollama": self.ollama_fast_model,
            "fake": "fake-fast",
        }[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton (overridable in tests via dependency injection)."""
    return Settings()
