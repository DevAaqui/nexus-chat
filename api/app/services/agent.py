"""Provider-agnostic agent loop: stream a model turn, run requested tools, repeat."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from app.llm.base import (
    ChatRequest,
    LLMProvider,
    Message,
    TextDelta,
    ToolCall,
    ToolResult,
    TurnComplete,
    Usage,
)
from app.tools.registry import ToolContext, ToolRegistry


@dataclass(frozen=True)
class ToolCallStarted:
    call: ToolCall


@dataclass(frozen=True)
class ToolCallFinished:
    call: ToolCall
    result: ToolResult


@dataclass
class AgentDone:
    """Final outcome of the loop."""

    text: str
    usage: Usage
    model: str
    model_calls: int
    tool_runs: list[ToolCallFinished] = field(default_factory=list)
    stop_reason: str = "end_turn"


AgentEvent = TextDelta | ToolCallStarted | ToolCallFinished | AgentDone


async def run_agent(
    provider: LLMProvider,
    *,
    messages: list[Message],
    system: str,
    registry: ToolRegistry,
    ctx: ToolContext,
    tools_enabled: bool = True,
    temperature: float | None = None,
    max_tokens: int = 4096,
    max_iterations: int = 6,
) -> AsyncIterator[AgentEvent]:
    """Run model turns until the model stops calling tools (or the iteration cap is hit).

    Text deltas are forwarded as they stream. All tool calls from one model turn run
    concurrently and their results go back together in a single message.
    """
    conversation = list(messages)
    specs = registry.specs() if tools_enabled else []
    usage = Usage()
    text_parts: list[str] = []
    tool_runs: list[ToolCallFinished] = []
    model = provider.model_for(ChatRequest(messages=[]))

    for iteration in range(1, max_iterations + 1):
        request = ChatRequest(
            messages=conversation,
            system=system,
            tools=specs,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        turn: TurnComplete | None = None
        async for event in provider.stream_chat(request):
            if isinstance(event, TextDelta):
                yield event
            else:
                turn = event
        assert turn is not None, "providers always finish with TurnComplete"
        usage = usage + turn.usage
        model = turn.model
        if turn.text:
            text_parts.append(turn.text)

        if not turn.tool_calls:
            yield AgentDone("\n\n".join(text_parts), usage, model, iteration, tool_runs, turn.stop_reason)
            return

        conversation.append(
            Message(
                role="assistant",
                content=turn.text,
                tool_calls=turn.tool_calls,
                provider_state=turn.provider_state,
            )
        )
        for call in turn.tool_calls:
            yield ToolCallStarted(call)
        results = await asyncio.gather(*(registry.execute(call, ctx) for call in turn.tool_calls))
        for call, result in zip(turn.tool_calls, results, strict=True):
            finished = ToolCallFinished(call, result)
            tool_runs.append(finished)
            yield finished
        conversation.append(Message(role="tool", tool_results=list(results)))

    notice = f"Stopped after {max_iterations} tool-calling rounds without a final answer."
    yield TextDelta(("\n\n" if text_parts else "") + notice)
    text_parts.append(notice)
    yield AgentDone("\n\n".join(text_parts), usage, model, max_iterations, tool_runs, "max_iterations")
