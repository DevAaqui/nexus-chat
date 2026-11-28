from collections.abc import AsyncIterator

from app.llm.base import (
    ChatRequest,
    LLMProvider,
    Message,
    StreamEvent,
    TextDelta,
    ToolCall,
    TurnComplete,
    Usage,
)
from app.llm.fake_provider import FakeProvider
from app.services.agent import AgentDone, ToolCallFinished, ToolCallStarted, run_agent
from app.tools import default_registry
from app.tools.registry import ToolContext


class ScriptedProvider(LLMProvider):
    """Replays a fixed list of turns and records the requests it receives."""

    name = "scripted"

    def __init__(self, turns: list[TurnComplete]) -> None:
        super().__init__("scripted", "scripted-fast")
        self.turns = turns
        self.requests: list[ChatRequest] = []

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        turn = self.turns[min(len(self.requests) - 1, len(self.turns) - 1)]
        if turn.text:
            yield TextDelta(turn.text)
        yield turn

    async def generate_structured(self, request, schema):  # pragma: no cover - unused
        raise NotImplementedError


async def _collect(provider: LLMProvider, text: str, **kwargs) -> list:
    return [
        event
        async for event in run_agent(
            provider,
            messages=[Message(role="user", content=text)],
            system="test",
            registry=default_registry(),
            ctx=ToolContext(),
            **kwargs,
        )
    ]


async def test_fake_provider_tool_round_trip() -> None:
    events = await _collect(FakeProvider(), "convert 10 km to miles")
    kinds = [type(e).__name__ for e in events]
    assert kinds[:2] == ["ToolCallStarted", "ToolCallFinished"]
    finished = next(e for e in events if isinstance(e, ToolCallFinished))
    assert "6.21371 mi" in finished.result.content
    done = events[-1]
    assert isinstance(done, AgentDone)
    assert done.model_calls == 2
    assert "6.21371" in done.text


async def test_parallel_tool_calls_return_together() -> None:
    provider = ScriptedProvider(
        [
            TurnComplete(
                text="Let me compute both.",
                tool_calls=[
                    ToolCall("a", "calculator", {"expression": "1+1"}),
                    ToolCall("b", "calculator", {"expression": "2*3"}),
                ],
                stop_reason="tool_use",
                usage=Usage(10, 5),
                model="scripted",
            ),
            TurnComplete(
                text="2 and 6.", tool_calls=[], stop_reason="end_turn", usage=Usage(20, 3), model="scripted"
            ),
        ]
    )
    events = await _collect(provider, "go")
    second_request = provider.requests[1].messages
    assert [m.role for m in second_request] == ["user", "assistant", "tool"]
    assert [r.content for r in second_request[-1].tool_results] == ["1+1 = 2", "2*3 = 6"]
    done = events[-1]
    assert done.text == "Let me compute both.\n\n2 and 6."
    assert done.usage == Usage(30, 8)
    assert sum(isinstance(e, ToolCallStarted) for e in events) == 2


async def test_iteration_cap_stops_runaway_loops() -> None:
    looping = TurnComplete(
        text="",
        tool_calls=[ToolCall("x", "calculator", {"expression": "1"})],
        stop_reason="tool_use",
        usage=Usage(1, 1),
        model="scripted",
    )
    provider = ScriptedProvider([looping])
    events = await _collect(provider, "loop", max_iterations=3)
    done = events[-1]
    assert len(provider.requests) == 3
    assert done.stop_reason == "max_iterations"
    assert "Stopped after 3" in done.text


async def test_tools_can_be_disabled() -> None:
    events = await _collect(FakeProvider(), "calculate 2+2", tools_enabled=False)
    assert not any(isinstance(e, ToolCallStarted) for e in events)
