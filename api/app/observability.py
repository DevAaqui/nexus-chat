"""Per-request metrics: latency, time-to-first-token, token usage and estimated cost."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.llm.base import Usage

logger = logging.getLogger("nexus.metrics")

#: USD per 1M tokens (input, output). Anthropic list prices as published at the time of
#: writing; extend or override with `MODEL_PRICING_JSON`. Unknown models report no cost
#: rather than a guessed one.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "fake-chat": (0.0, 0.0),
    "fake-fast": (0.0, 0.0),
}


def estimate_cost(
    model: str,
    usage: Usage,
    *,
    provider: str,
    overrides: dict[str, tuple[float, float]] | None = None,
) -> float | None:
    """Estimated USD cost of `usage`, or None when the model's price is unknown.

    Local Ollama models are free to run. Prompt-cache tokens use Anthropic's multipliers
    (5-minute cache writes at 1.25x input, cache reads at 0.1x input).
    """
    if provider == "ollama":
        return 0.0
    table = {**DEFAULT_PRICING, **(overrides or {})}
    price = table.get(model)
    if price is None:
        # Responses may echo a dated/aliased id; match by prefix as a fallback.
        price = next((p for name, p in table.items() if model.startswith(name)), None)
    if price is None:
        return None
    input_price, output_price = price
    weighted_input = usage.input_tokens + 1.25 * usage.cache_write_tokens + 0.1 * usage.cache_read_tokens
    return round((weighted_input * input_price + usage.output_tokens * output_price) / 1_000_000, 6)


@dataclass
class RequestTimer:
    """Measures wall-clock latency and time to first token for one request."""

    started: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None

    def mark_first_token(self) -> None:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()

    @property
    def latency_ms(self) -> int:
        return int((time.perf_counter() - self.started) * 1000)

    @property
    def ttft_ms(self) -> int | None:
        if self.first_token_at is None:
            return None
        return int((self.first_token_at - self.started) * 1000)


@dataclass
class RequestMetrics:
    """What we log and return to the UI for each assistant turn."""

    provider: str
    model: str
    latency_ms: int
    ttft_ms: int | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    tool_calls: int
    model_calls: int

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)

    def log(self, conversation_id: str) -> None:
        logger.info(
            "chat_request conversation=%s provider=%s model=%s latency_ms=%d ttft_ms=%s "
            "input_tokens=%d output_tokens=%d cost_usd=%s tool_calls=%d model_calls=%d",
            conversation_id,
            self.provider,
            self.model,
            self.latency_ms,
            self.ttft_ms,
            self.input_tokens,
            self.output_tokens,
            self.cost_usd,
            self.tool_calls,
            self.model_calls,
        )
