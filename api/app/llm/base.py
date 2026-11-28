"""Provider-agnostic LLM interface.

Every adapter (Anthropic, OpenAI, Ollama, Fake) converts these normalized types to and
from its own wire format, so the rest of the app — memory, the agent loop, persistence —
never imports a vendor SDK.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

Role = Literal["user", "assistant", "tool"]
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ImagePart:
    """An inline image attached to a user message (base64, no data-URL prefix)."""

    media_type: str
    data: str


@dataclass(frozen=True)
class ToolCall:
    """A model's request to run a tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """The output of a tool call, fed back to the model."""

    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    """A normalized chat message.

    `provider_state` is an opaque, adapter-owned payload (e.g. Anthropic's raw content
    blocks including thinking blocks) that lets an adapter replay an assistant turn
    byte-for-byte inside a single agent loop. It is never persisted.
    """

    role: Role
    content: str = ""
    images: list[ImagePart] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    provider_state: Any = None


@dataclass(frozen=True)
class ToolSpec:
    """A tool definition expressed as JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class Usage:
    """Token accounting for one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


@dataclass(frozen=True)
class TextDelta:
    """An incremental chunk of assistant text."""

    text: str


@dataclass
class TurnComplete:
    """Emitted once at the end of every model call."""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    model: str
    provider_state: Any = None


StreamEvent = TextDelta | TurnComplete


@dataclass
class ChatRequest:
    """Everything an adapter needs to make one model call."""

    messages: list[Message]
    system: str | None = None
    tools: list[ToolSpec] = field(default_factory=list)
    temperature: float | None = None
    max_tokens: int = 4096
    fast: bool = False


@dataclass
class StructuredResult[M: BaseModel]:
    """A schema-validated object plus the usage that produced it."""

    value: M
    usage: Usage
    model: str


class ProviderError(RuntimeError):
    """Raised by adapters for errors the user should see (refusals, bad config, ...)."""


def estimate_tokens(text: str) -> int:
    """Cheap, provider-independent token estimate (~4 characters per token for English).

    Used for context budgeting where a network round-trip per message would be too slow.
    Authoritative counts come back from each provider in `Usage`.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class LLMProvider(ABC):
    """Abstract base class every model adapter implements."""

    #: Short identifier, e.g. "anthropic".
    name: str
    #: Whether the chat model accepts image inputs.
    supports_vision: bool = True
    #: Whether the provider honours a sampling temperature.
    supports_temperature: bool = True

    def __init__(self, chat_model: str, fast_model: str) -> None:
        self.chat_model = chat_model
        self.fast_model = fast_model

    def model_for(self, request: ChatRequest) -> str:
        """Pick the chat or the cheap model for a request."""
        return self.fast_model if request.fast else self.chat_model

    @abstractmethod
    def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Stream one model call: zero or more `TextDelta`s, then exactly one `TurnComplete`."""

    async def complete(self, request: ChatRequest) -> TurnComplete:
        """Non-streaming convenience wrapper around `stream_chat`."""
        final: TurnComplete | None = None
        async for event in self.stream_chat(request):
            if isinstance(event, TurnComplete):
                final = event
        if final is None:  # pragma: no cover - adapters always emit TurnComplete
            raise ProviderError("Provider stream ended without a final turn")
        return final

    @abstractmethod
    async def generate_structured(self, request: ChatRequest, schema: type[T]) -> StructuredResult[T]:
        """Return an instance of `schema`, validated by Pydantic."""

    def count_tokens(self, text: str) -> int:
        """Approximate token count for `text` (adapters may override with a real tokenizer)."""
        return estimate_tokens(text)

    async def aclose(self) -> None:  # noqa: B027 - optional hook, intentionally empty
        """Release network resources."""
