"""Adapter tests against mocked HTTP transports — no network, no API keys."""

import json

import httpx
import httpx2
import pytest
from pydantic import BaseModel

from app.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider, to_anthropic_messages
from app.llm.base import (
    ChatRequest,
    ImagePart,
    Message,
    ProviderError,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolSpec,
)
from app.llm.ollama_provider import OllamaProvider, to_ollama_messages
from app.llm.openai_provider import OpenAIProvider, to_openai_messages

CALC = ToolSpec("calculator", "math", {"type": "object", "properties": {"expression": {"type": "string"}}})

HISTORY = [
    Message(role="user", content="what is this?", images=[ImagePart("image/png", "iVBORw0K")]),
    Message(
        role="assistant",
        content="Checking.",
        tool_calls=[ToolCall("t1", "calculator", {"expression": "1+1"})],
    ),
    Message(role="tool", tool_results=[ToolResult("t1", "calculator", "2")]),
]


def test_anthropic_message_conversion() -> None:
    out = to_anthropic_messages(HISTORY)
    assert out[0]["content"][0]["type"] == "image"
    assert out[0]["content"][1]["text"] == "what is this?"
    assert out[1]["content"][1] == {
        "type": "tool_use",
        "id": "t1",
        "name": "calculator",
        "input": {"expression": "1+1"},
    }
    assert out[2]["role"] == "user"
    assert out[2]["content"][0]["tool_use_id"] == "t1"
    # Raw provider content is replayed verbatim when present (keeps thinking blocks intact).
    raw = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    assert to_anthropic_messages([Message(role="assistant", provider_state=raw)])[0]["content"] is raw


def test_openai_message_conversion() -> None:
    out = to_openai_messages(HISTORY, "sys")
    assert out[0] == {"role": "system", "content": "sys"}
    assert out[1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert json.loads(out[2]["tool_calls"][0]["function"]["arguments"]) == {"expression": "1+1"}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "2"}


def test_ollama_message_conversion() -> None:
    out = to_ollama_messages(HISTORY, None)
    assert out[0]["images"] == ["iVBORw0K"]
    assert out[1]["tool_calls"][0]["function"]["arguments"] == {"expression": "1+1"}
    assert out[2] == {"role": "tool", "content": "2", "tool_name": "calculator"}


def _sse(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _anthropic_stream(stop_reason: str = "tool_use") -> bytes:
    return _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-5-5",
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 25, "output_tokens": 1, "cache_read_input_tokens": 5},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me "}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "check."}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "toolu_1", "name": "calculator", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"expression": "2+2"}'},
            },
            {"type": "content_block_stop", "index": 1},
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 30},
            },
            {"type": "message_stop"},
        ]
    )


async def test_anthropic_streaming_tool_call_and_fallback_params() -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            200, content=_anthropic_stream(), headers={"content-type": "text/event-stream"}
        )

    import anthropic

    client = anthropic.AsyncAnthropic(
        api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    provider = AnthropicProvider("claude-sonnet-5-5", "claude-haiku-5-5", client=client)
    request = ChatRequest(
        messages=[Message(role="user", content="2+2?")], system="sys", tools=[CALC], temperature=0.9
    )
    events = [e async for e in provider.stream_chat(request)]

    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Let me ", "check."]
    final = events[-1]
    assert final.tool_calls == [ToolCall("toolu_1", "calculator", {"expression": "2+2"})]
    assert final.usage.input_tokens == 25
    assert final.usage.output_tokens == 30
    assert final.usage.cache_read_tokens == 5
    assert final.provider_state is not None

    body = json.loads(seen[0].content)
    assert body["model"] == "claude-sonnet-5-5"
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in seen[0].headers["anthropic-beta"]
    assert body["output_config"] == {"effort": "low"}
    assert "temperature" not in body  # current Claude models reject sampling params
    assert body["tools"][0]["eager_input_streaming"] is True


async def test_anthropic_refusal_raises_provider_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, content=_anthropic_stream("refusal"), headers={"content-type": "text/event-stream"}
        )

    import anthropic

    client = anthropic.AsyncAnthropic(
        api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    provider = AnthropicProvider(
        "claude-sonnet-5-5", "claude-haiku-5-5", client=client, refusal_fallback=False
    )
    with pytest.raises(ProviderError, match="declined"):
        _ = [e async for e in provider.stream_chat(ChatRequest(messages=[Message(role="user", content="x")]))]


async def test_openai_streaming_accumulates_tool_call_fragments() -> None:
    def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
        payload = {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-test",
            "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if usage:
            payload["usage"] = usage
        return f"data: {json.dumps(payload)}\n\n"

    body = "".join(
        [
            chunk({"role": "assistant", "content": "Hi"}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expr'},
                        }
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'ession": "3*3"}'}}]}),
            chunk({}, finish="tool_calls"),
            chunk(None, usage={"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}),
            "data: [DONE]\n\n",
        ]
    ).encode()
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})

    import openai

    client = openai.AsyncOpenAI(
        api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )
    provider = OpenAIProvider("gpt-test", "gpt-test-mini", client=client)
    events = [
        e
        async for e in provider.stream_chat(
            ChatRequest(messages=[Message(role="user", content="hi")], tools=[CALC], temperature=0.2)
        )
    ]
    final = events[-1]
    assert final.text == "Hi"
    assert final.tool_calls == [ToolCall("call_1", "calculator", {"expression": "3*3"})]
    assert (final.usage.input_tokens, final.usage.output_tokens) == (11, 7)
    sent = json.loads(seen[0].content)
    assert sent["temperature"] == 0.2
    assert sent["stream_options"] == {"include_usage": True}


class Meta(BaseModel):
    title: str
    tags: list[str]


async def test_ollama_streaming_and_structured_output() -> None:
    lines = [
        {"message": {"role": "assistant", "content": "Hel"}, "done": False},
        {
            "message": {
                "role": "assistant",
                "content": "lo",
                "tool_calls": [{"function": {"name": "calculator", "arguments": {"expression": "1+2"}}}],
            },
            "done": False,
        },
        {
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 12,
            "eval_count": 4,
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["stream"]:
            assert payload["options"]["temperature"] == 0.5
            return httpx.Response(200, content="\n".join(json.dumps(line) for line in lines).encode())
        assert payload["format"]["type"] == "object"
        content = json.dumps({"title": "Local models", "tags": ["ollama"]})
        return httpx.Response(
            200, json={"message": {"content": content}, "prompt_eval_count": 3, "eval_count": 2}
        )

    client = httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))
    provider = OllamaProvider("llama3.2", "llama3.2", client=client)
    events = [
        e
        async for e in provider.stream_chat(
            ChatRequest(messages=[Message(role="user", content="hi")], tools=[CALC], temperature=0.5)
        )
    ]
    final = events[-1]
    assert final.text == "Hello"
    assert final.tool_calls[0].arguments == {"expression": "1+2"}
    assert (final.usage.input_tokens, final.usage.output_tokens) == (12, 4)

    result = await provider.generate_structured(
        ChatRequest(messages=[Message(role="user", content="x")]), Meta
    )
    assert result.value == Meta(title="Local models", tags=["ollama"])
