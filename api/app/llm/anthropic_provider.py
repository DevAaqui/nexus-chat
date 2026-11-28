"""Anthropic (Claude) adapter built on the official `anthropic` Python SDK.

Notes on current Claude models that shape this adapter:

* Sampling parameters (`temperature`, `top_p`, `top_k`) are not accepted by current Claude
  models, so `supports_temperature` is False and the UI disables the slider for Claude.
  Depth/cost is tuned with `output_config.effort` instead (default `low`, suited to chat).
* Adaptive thinking is on by default. Within one agent loop the assistant turn is replayed
  using the raw content blocks (`provider_state`) so thinking blocks are passed back
  unchanged alongside `tool_use` blocks.
* Server-side refusal fallback (`fallbacks: "default"`) is enabled for the chat model by
  default; disable with `ANTHROPIC_REFUSAL_FALLBACK=false`.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.llm.base import (
    ChatRequest,
    LLMProvider,
    Message,
    ProviderError,
    StreamEvent,
    StructuredResult,
    T,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
    Usage,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_MAX_JSON_RETRIES = 2


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert normalized messages to Anthropic Messages API params."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "user":
            blocks: list[dict[str, Any]] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": img.media_type, "data": img.data},
                }
                for img in msg.images
            ]
            blocks.append({"type": "text", "text": msg.content or "(image)"})
            out.append({"role": "user", "content": blocks})
        elif msg.role == "assistant":
            if msg.provider_state is not None:
                out.append({"role": "assistant", "content": msg.provider_state})
                continue
            content: list[dict[str, Any]] = []
            if msg.content:
                content.append({"type": "text", "text": msg.content})
            content.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in msg.tool_calls
            )
            if content:
                out.append({"role": "assistant", "content": content})
        else:  # tool results travel in a user turn, all results in one message
            out.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.tool_call_id,
                            "content": r.content,
                            "is_error": r.is_error,
                        }
                        for r in msg.tool_results
                    ],
                }
            )
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert tool specs; inputs stream eagerly and are validated by the tool registry."""
    return [
        {
            "name": t.name,
            "description": t.description,
            "input_schema": t.parameters,
            "eager_input_streaming": True,
        }
        for t in tools
    ]


def _usage(raw: Any) -> Usage:
    return Usage(
        input_tokens=raw.input_tokens or 0,
        output_tokens=raw.output_tokens or 0,
        cache_read_tokens=getattr(raw, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(raw, "cache_creation_input_tokens", 0) or 0,
    )


def _refusal_message(message: Any) -> str:
    details = getattr(message, "stop_details", None)
    category = getattr(details, "category", None) if details else None
    suffix = f" (category: {category})" if category else ""
    return f"The model declined to answer this request{suffix}."


class AnthropicProvider(LLMProvider):
    """Claude via the Messages API with streaming, tool use, vision and structured output."""

    name = "anthropic"
    supports_vision = True
    supports_temperature = False

    def __init__(
        self,
        chat_model: str,
        fast_model: str,
        *,
        api_key: str | None = None,
        effort: str = "low",
        refusal_fallback: bool = True,
        timeout: float = 120.0,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        super().__init__(chat_model, fast_model)
        # With api_key=None the SDK resolves credentials from the environment.
        self.client = client or anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout)
        self.effort = effort
        self.refusal_fallback = refusal_fallback

    def _params(self, request: ChatRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model_for(request),
            "max_tokens": request.max_tokens,
            "messages": to_anthropic_messages(request.messages),
            "output_config": {"effort": "low" if request.fast else self.effort},
        }
        if request.system:
            params["system"] = request.system
        if request.tools:
            params["tools"] = to_anthropic_tools(request.tools)
        return params

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        params = self._params(request)
        use_fallback = self.refusal_fallback and not request.fast
        json_failures = 0
        emitted = False
        while True:
            try:
                if use_fallback:
                    stream_cm = self.client.beta.messages.stream(
                        **params, betas=[FALLBACK_BETA], fallbacks="default"
                    )
                else:
                    stream_cm = self.client.messages.stream(**params)
                async with stream_cm as stream:
                    async for event in stream:
                        if event.type == "text":
                            emitted = True
                            yield TextDelta(event.text)
                    final = await stream.get_final_message()
                break
            except ValueError:
                # Eager tool-input streaming: JSON the SDK could not parse at all raises
                # from the stream iterator before a tool_use id exists. Re-issue (bounded)
                # unless text has already reached the client.
                json_failures += 1
                if emitted or json_failures > _MAX_JSON_RETRIES:
                    raise ProviderError("Model produced unparseable tool input") from None
            except anthropic.AuthenticationError as exc:
                raise ProviderError("Anthropic authentication failed; check ANTHROPIC_API_KEY") from exc
            except anthropic.RateLimitError as exc:
                raise ProviderError("Anthropic rate limit reached; retry shortly") from exc
            except anthropic.APIStatusError as exc:
                raise ProviderError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
            except anthropic.APIConnectionError as exc:
                raise ProviderError("Could not reach the Anthropic API") from exc

        if final.stop_reason == "refusal":
            raise ProviderError(_refusal_message(final))

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in final.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else {}
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=args))

        if final.stop_reason == "max_tokens" and tool_calls:
            # A truncated tool input can still parse as a partial object; never run it.
            raise ProviderError("Response hit max_tokens while writing a tool call")

        yield TurnComplete(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=final.stop_reason or "end_turn",
            usage=_usage(final.usage),
            model=final.model,
            provider_state=final.content,
        )

    async def generate_structured(self, request: ChatRequest, schema: type[T]) -> StructuredResult[T]:
        params = self._params(request)
        params.pop("tools", None)
        try:
            response = await self.client.messages.parse(**params, output_format=schema)
        except anthropic.APIError as exc:
            raise ProviderError(f"Structured output request failed: {exc}") from exc
        if response.stop_reason == "refusal":
            raise ProviderError(_refusal_message(response))
        parsed = response.parsed_output
        if parsed is None:
            text = "".join(b.text for b in response.content if b.type == "text")
            parsed = schema.model_validate(json.loads(text))
        return StructuredResult(value=parsed, usage=_usage(response.usage), model=response.model)

    async def aclose(self) -> None:
        await self.client.close()
