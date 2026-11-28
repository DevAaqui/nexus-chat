"""A deterministic, offline provider for tests and key-less demos.

It is not a language model: it pattern-matches the latest user message to decide whether
to call a tool, and otherwise produces a templated reply. That is enough to exercise the
whole pipeline (streaming, the agent loop, tool rendering, citations, memory, structured
output, cost tracking) without network access.
"""

from __future__ import annotations

import asyncio
import re
import typing
from collections import Counter
from collections.abc import AsyncIterator
from typing import Any

from app.llm.base import (
    ChatRequest,
    LLMProvider,
    Message,
    StreamEvent,
    StructuredResult,
    T,
    TextDelta,
    ToolCall,
    TurnComplete,
    Usage,
    estimate_tokens,
)

_STOPWORD_TEXT = """
a an and are as at be but by can could do does for from had has have how i if in into is it its
me my of on or our please say so tell than that the their them then there these this to up us was
we what when where which who why will with would you your about just
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

_CALC = re.compile(
    r"(?:calculate|compute|evaluate|what is|what's)\s+([\d\s+\-*/().^%a-z,]*\d[\d\s+\-*/().^%,]*\)?)", re.I
)
_BARE_EXPR = re.compile(r"^\s*([\d\s+\-*/().^%]+[+\-*/^%][\d\s+\-*/().^%]+)\s*\??$")
_CONVERT = re.compile(r"convert\s+(-?[\d.]+)\s*([a-zA-Z°]+)\s+(?:to|into|in)\s+([a-zA-Z°]+)", re.I)
_TIME = re.compile(r"\b(what time|current time|time is it|today's date|what day|what's the date)\b", re.I)
_TZ = re.compile(r"\bin\s+([A-Z][A-Za-z_]+/[A-Za-z_]+|UTC)\b")
_DOCS = re.compile(r"\b(document|documents|docs|uploaded|file|files|pdf|according to|knowledge base)\b", re.I)


def _keywords(text: str, limit: int) -> list[str]:
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", text.lower()) if w not in _STOPWORDS]
    return [w for w, _ in Counter(words).most_common(limit)]


def _last_user(messages: list[Message]) -> Message | None:
    return next((m for m in reversed(messages) if m.role == "user"), None)


class FakeProvider(LLMProvider):
    """Deterministic stand-in for a real model."""

    name = "fake"
    supports_vision = True
    supports_temperature = True

    def __init__(
        self, chat_model: str = "fake-chat", fast_model: str = "fake-fast", *, delay_s: float = 0.0
    ) -> None:
        super().__init__(chat_model, fast_model)
        self.delay_s = delay_s

    # -- decision logic ---------------------------------------------------
    def _plan_tool_call(self, request: ChatRequest) -> ToolCall | None:
        available = {t.name for t in request.tools}
        if not available or not request.messages or request.messages[-1].role != "user":
            return None
        text = request.messages[-1].content
        call_id = f"fake_{len(request.messages)}"

        if "unit_converter" in available and (m := _CONVERT.search(text)):
            return ToolCall(
                call_id,
                "unit_converter",
                {"value": float(m.group(1)), "from_unit": m.group(2), "to_unit": m.group(3)},
            )
        if "calculator" in available and ((m := _CALC.search(text)) or (m := _BARE_EXPR.match(text))):
            return ToolCall(call_id, "calculator", {"expression": m.group(1).strip().rstrip("?").strip()})
        if "current_time" in available and _TIME.search(text):
            tz = _TZ.search(text)
            return ToolCall(call_id, "current_time", {"timezone": tz.group(1) if tz else "UTC"})
        if "search_documents" in available and _DOCS.search(text):
            return ToolCall(call_id, "search_documents", {"query": text})
        return None

    def _reply_text(self, request: ChatRequest) -> str:
        last = request.messages[-1] if request.messages else None
        if last is not None and last.role == "tool":
            parts = []
            for result in last.tool_results:
                if result.is_error:
                    parts.append(f"The `{result.name}` tool reported an error: {result.content}")
                elif result.name == "search_documents":
                    parts.append(f"Here is what the uploaded documents say:\n\n{result.content}")
                else:
                    parts.append(f"The `{result.name}` tool returned: {result.content}")
            return "\n\n".join(parts)

        if request.fast:  # used for rolling summaries
            lines: list[str] = []
            for m in request.messages:
                for line in m.content.splitlines():
                    line = line.removeprefix("- ")
                    if re.match(r"^(user|assistant):", line):
                        lines.append("- " + " ".join(line.split()[:16]))
            return "\n".join(dict.fromkeys(lines[-12:]))

        user = _last_user(request.messages)
        if user is None:
            return "Hello! Ask me anything."
        prior = sum(1 for m in request.messages if m.role in ("user", "assistant")) - 1
        lines = [f"(offline demo mode) You said: “{user.content.strip()}”"]
        if user.images:
            kinds = ", ".join(sorted({img.media_type for img in user.images}))
            lines.append(f"I received {len(user.images)} image(s) ({kinds}).")
        if request.system and "Summary of earlier conversation" in request.system:
            lines.append("I am also carrying a rolling summary of older turns.")
        lines.append(f"I can see {prior} earlier message(s) in my context window.")
        lines.append(
            "Set LLM_PROVIDER to anthropic, openai or ollama for real answers. "
            "Try: 'calculate (12.5 * 4) ^ 2', 'convert 10 km to miles', "
            "'what time is it in Asia/Kolkata', or ask about your uploaded documents."
        )
        return "\n\n".join(lines)

    # -- LLMProvider ------------------------------------------------------
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        prompt_text = (request.system or "") + "".join(m.content for m in request.messages)
        usage_in = estimate_tokens(prompt_text) + sum(85 * len(m.images) for m in request.messages)

        call = self._plan_tool_call(request)
        if call is not None:
            yield TurnComplete(
                text="",
                tool_calls=[call],
                stop_reason="tool_use",
                usage=Usage(input_tokens=usage_in, output_tokens=12),
                model=self.model_for(request),
            )
            return

        text = self._reply_text(request)
        for token in re.findall(r"\S+\s*", text):
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            yield TextDelta(token)
        yield TurnComplete(
            text=text,
            tool_calls=[],
            stop_reason="end_turn",
            usage=Usage(input_tokens=usage_in, output_tokens=estimate_tokens(text)),
            model=self.model_for(request),
        )

    async def generate_structured(self, request: ChatRequest, schema: type[T]) -> StructuredResult[T]:
        source = " ".join(m.content for m in request.messages if m.role == "user")
        # The prompt for titling wraps the transcript; prefer the transcript's first user line.
        match = re.search(r"user:\s*(.+)", source)
        basis = match.group(1) if match else source
        hints = typing.get_type_hints(schema)
        data: dict[str, Any] = {}
        for field_name in schema.model_fields:
            hint = hints.get(field_name)
            if typing.get_origin(hint) is list:
                data[field_name] = _keywords(basis, 3) or ["general"]
            elif "title" in field_name:
                words = basis.split()[:6]
                title = " ".join(words)
                data[field_name] = title[:1].upper() + title[1:] if title else "New conversation"
            else:
                data[field_name] = basis[:200]
        value = schema.model_validate(data)
        usage = Usage(input_tokens=estimate_tokens(source), output_tokens=estimate_tokens(str(data)))
        return StructuredResult(value=value, usage=usage, model=self.fast_model)
