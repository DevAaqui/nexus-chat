"""Ollama adapter using the native `/api/chat` endpoint (NDJSON streaming).

Runs fully locally. Tool calling and vision depend on the pulled model (e.g. `llama3.2`
supports tools, `llama3.2-vision` accepts images).
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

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


def to_ollama_messages(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
    """Convert normalized messages to Ollama chat messages."""
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        if msg.role == "user":
            entry: dict[str, Any] = {"role": "user", "content": msg.content}
            if msg.images:
                entry["images"] = [img.data for img in msg.images]
            out.append(entry)
        elif msg.role == "assistant":
            entry = {"role": "assistant", "content": msg.content}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.arguments}} for c in msg.tool_calls
                ]
            out.append(entry)
        else:
            out.extend({"role": "tool", "content": r.content, "tool_name": r.name} for r in msg.tool_results)
    return out


def to_ollama_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


class OllamaProvider(LLMProvider):
    """Local models served by Ollama."""

    name = "ollama"
    supports_vision = True
    supports_temperature = True

    def __init__(
        self,
        chat_model: str,
        fast_model: str,
        *,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(chat_model, fast_model)
        self.client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_for(request),
            "messages": to_ollama_messages(request.messages, request.system),
            "stream": stream,
            "options": {"num_predict": request.max_tokens},
        }
        if request.temperature is not None:
            payload["options"]["temperature"] = request.temperature
        if request.tools:
            payload["tools"] = to_ollama_tools(request.tools)
        return payload

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        payload = self._payload(request, stream=True)
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage = Usage()
        stop_reason = "stop"
        try:
            async with self.client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode(errors="replace")
                    raise ProviderError(f"Ollama error ({response.status_code}): {body[:300]}")
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise ProviderError(f"Ollama error: {chunk['error']}")
                    message = chunk.get("message") or {}
                    if content := message.get("content"):
                        text_parts.append(content)
                        yield TextDelta(content)
                    for call in message.get("tool_calls") or []:
                        fn = call.get("function", {})
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            args = json.loads(args or "{}")
                        tool_calls.append(
                            ToolCall(
                                id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                                name=fn.get("name", ""),
                                arguments=args,
                            )
                        )
                    if chunk.get("done"):
                        stop_reason = chunk.get("done_reason") or "stop"
                        usage = Usage(
                            input_tokens=chunk.get("prompt_eval_count", 0) or 0,
                            output_tokens=chunk.get("eval_count", 0) or 0,
                        )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Could not reach Ollama at {self.client.base_url}") from exc

        yield TurnComplete(
            text="".join(text_parts),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=payload["model"],
        )

    async def generate_structured(self, request: ChatRequest, schema: type[T]) -> StructuredResult[T]:
        payload = self._payload(request, stream=False)
        payload.pop("tools", None)
        payload["format"] = schema.model_json_schema()  # Ollama constrains output to the schema
        try:
            response = await self.client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama structured output failed: {exc}") from exc
        data = response.json()
        value = schema.model_validate_json(data["message"]["content"])
        usage = Usage(
            input_tokens=data.get("prompt_eval_count", 0) or 0,
            output_tokens=data.get("eval_count", 0) or 0,
        )
        return StructuredResult(value=value, usage=usage, model=payload["model"])

    async def aclose(self) -> None:
        await self.client.aclose()
