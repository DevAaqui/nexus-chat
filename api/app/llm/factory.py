"""Build the configured `LLMProvider` from settings."""

from __future__ import annotations

from app.config import Settings
from app.llm.base import LLMProvider


def create_provider(settings: Settings) -> LLMProvider:
    """Instantiate the adapter selected by `LLM_PROVIDER`.

    SDK imports are deferred so an unused provider's package never has to load.
    """
    match settings.llm_provider:
        case "anthropic":
            from app.llm.anthropic_provider import AnthropicProvider

            return AnthropicProvider(
                settings.anthropic_chat_model,
                settings.anthropic_fast_model,
                api_key=settings.anthropic_api_key,
                effort=settings.anthropic_effort,
                refusal_fallback=settings.anthropic_refusal_fallback,
                timeout=settings.request_timeout_s,
            )
        case "openai":
            from app.llm.openai_provider import OpenAIProvider

            return OpenAIProvider(
                settings.openai_chat_model,
                settings.openai_fast_model,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                timeout=settings.request_timeout_s,
            )
        case "ollama":
            from app.llm.ollama_provider import OllamaProvider

            return OllamaProvider(
                settings.ollama_chat_model,
                settings.ollama_fast_model,
                base_url=settings.ollama_base_url,
                timeout=settings.request_timeout_s,
            )
        case "fake":
            from app.llm.fake_provider import FakeProvider

            return FakeProvider(delay_s=settings.fake_stream_delay_s)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")  # pragma: no cover
