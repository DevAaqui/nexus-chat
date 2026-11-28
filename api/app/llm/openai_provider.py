"""OpenAI adapter using the Chat Completions API (works with any compatible endpoint)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import openai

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


def to_openai_messages(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
    """Convert normalized messages to Chat Completions params."""
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        if msg.role == "user":
            if msg.images:
                parts: list[dict[str, Any]] = [{"type": "text", "text": msg.content or "(image)"}]
                parts.extend(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{img.media_type};base64,{img.data}"},
                    }
                    for img in msg.images
                )
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
            out.append(entry)
        else:
            out.extend(
                {"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
                for r in msg.tool_results
            )
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return value if isinstance(value, dict) else {"__invalid_json__": raw}


class OpenAIProvider(LLMProvider):
    """OpenAI (or OpenAI-compatible) chat models with streaming tool calls."""

    name = "openai"
    supports_vision = True
    supports_temperature = True

    def __init__(
        self,
        chat_model: str,
        fast_model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        super().__init__(chat_model, fast_model)
        self.client = client or openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def _params(self, request: ChatRequest) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model_for(request),
            "messages": to_openai_messages(request.messages, request.system),
            "max_completion_tokens": request.max_tokens,
        }
        if request.temperature is not None:
            params["temperature"] = request.temperature
        if request.tools:
            params["tools"] = to_openai_tools(request.tools)
        return params

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        params = self._params(request)
        text_parts: list[str] = []
        # Tool-call fragments arrive keyed by index; accumulate id/name/arguments.
        pending: dict[int, dict[str, str]] = {}
        usage = Usage()
        stop_reason = "stop"
        model = params["model"]
        try:
            stream = await self.client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True}
            )
            async for chunk in stream:
                model = chunk.model or model
                if chunk.usage:
                    usage = Usage(
                        input_tokens=chunk.usage.prompt_tokens or 0,
                        output_tokens=chunk.usage.completion_tokens or 0,
                    )
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    text_parts.append(delta.content)
                    yield TextDelta(delta.content)
                for tc in delta.tool_calls or []:
                    slot = pending.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
                if choice.finish_reason:
                    stop_reason = choice.finish_reason
        except openai.AuthenticationError as exc:
            raise ProviderError("OpenAI authentication failed; check OPENAI_API_KEY") from exc
        except openai.RateLimitError as exc:
            raise ProviderError("OpenAI rate limit reached; retry shortly") from exc
        except openai.APIStatusError as exc:
            raise ProviderError(f"OpenAI API error ({exc.status_code})") from exc
        except openai.APIConnectionError as exc:
            raise ProviderError("Could not reach the OpenAI API") from exc

        if stop_reason == "length" and pending:
            raise ProviderError("Response hit the token limit while writing a tool call")

        tool_calls = [
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=_parse_arguments(slot["arguments"]),
            )
            for idx, slot in sorted(pending.items())
        ]
        yield TurnComplete(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=model,
        )

    async def generate_structured(self, request: ChatRequest, schema: type[T]) -> StructuredResult[T]:
        params = self._params(request)
        params.pop("tools", None)
        try:
            completion = await self.client.chat.completions.parse(**params, response_format=schema)
        except openai.APIError as exc:
            raise ProviderError(f"Structured output request failed: {exc}") from exc
        message = completion.choices[0].message
        if message.parsed is None:
            raise ProviderError(message.refusal or "Model returned no structured output")
        usage = Usage(
            input_tokens=completion.usage.prompt_tokens if completion.usage else 0,
            output_tokens=completion.usage.completion_tokens if completion.usage else 0,
        )
        return StructuredResult(value=message.parsed, usage=usage, model=completion.model)

    async def aclose(self) -> None:
        await self.client.close()
