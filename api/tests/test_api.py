"""End-to-end HTTP tests: FastAPI + SQLite + FakeProvider + HashingEmbedder, fully offline."""

import base64

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.fake_provider import FakeProvider
from app.main import create_app
from tests.conftest import chat

PNG_1PX = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode()


def _events(events, name):
    return [data for event, data in events if event == name]


def test_health_and_config(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "provider": "fake"}
    config = client.get("/api/config").json()
    assert config["provider"] == "fake"
    assert set(config["tools"]) == {"calculator", "current_time", "unit_converter", "search_documents"}
    assert {p["id"] for p in config["personas"]} >= {"assistant", "engineer", "tutor", "concise"}


def test_chat_streams_tokens_persists_and_titles(client: TestClient) -> None:
    events = chat(client, "Tell me about rust ownership and borrowing", persona="engineer", temperature=0.2)
    names = [e for e, _ in events]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert names.count("token") > 5
    text = "".join(d["text"] for d in _events(events, "token"))
    assert "rust ownership" in text

    usage = _events(events, "usage")[0]
    assert usage["input_tokens"] > 0
    assert usage["output_tokens"] > 0
    assert usage["cost_usd"] == 0.0
    assert usage["latency_ms"] >= 0
    assert usage["ttft_ms"] is not None

    title = _events(events, "title")[0]
    assert title["title"].startswith("Tell me about rust")
    assert "rust" in title["tags"]

    conversation_id = events[0][1]["conversation_id"]
    detail = client.get(f"/api/conversations/{conversation_id}").json()
    assert detail["persona"] == "engineer"
    assert detail["temperature"] == 0.2
    assert detail["title"] == title["title"]
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["content"] == text
    assert detail["messages"][1]["metrics"]["model"] == "fake-chat"

    listed = client.get("/api/conversations").json()
    assert listed[0]["id"] == conversation_id


def test_follow_up_turn_sees_history_and_keeps_title(client: TestClient) -> None:
    first = chat(client, "hello")
    conversation_id = first[0][1]["conversation_id"]
    second = chat(client, "and again", conversation_id=conversation_id)
    text = "".join(d["text"] for d in _events(second, "token"))
    assert "2 earlier message(s)" in text
    assert not _events(second, "title")


def test_tool_calls_are_streamed_and_stored(client: TestClient) -> None:
    events = chat(client, "convert 212 F to C")
    call = _events(events, "tool_call")[0]
    result = _events(events, "tool_result")[0]
    assert call["name"] == "unit_converter"
    assert result["result"] == "212 F = 100 C"
    assert result["is_error"] is False
    detail = client.get(f"/api/conversations/{events[0][1]['conversation_id']}").json()
    assert detail["messages"][1]["tool_calls"][0]["result"] == "212 F = 100 C"


def test_rag_upload_search_and_citations(client: TestClient) -> None:
    doc = (
        "Nexus onboarding handbook.\n\n"
        "The VPN password rotates every 30 days and is managed by the platform team.\n\n"
        "Lunch is served at noon on Thursdays in the atrium."
    )
    upload = client.post("/api/documents", files={"file": ("handbook.md", doc.encode(), "text/markdown")})
    assert upload.status_code == 201, upload.text
    assert upload.json()["num_chunks"] >= 1
    assert upload.json()["searchable"]

    hits = client.get("/api/documents/search", params={"q": "when is lunch served"}).json()
    assert "Lunch is served" in hits[0]["text"]

    events = chat(client, "According to my documents, how often does the VPN password rotate?")
    assert _events(events, "tool_call")[0]["name"] == "search_documents"
    citations = _events(events, "citations")[0]["citations"]
    assert citations[0]["filename"] == "handbook.md"
    assert citations[0]["index"] == 1
    text = "".join(d["text"] for d in _events(events, "token"))
    assert "30 days" in text

    docs = client.get("/api/documents").json()
    assert len(docs) == 1
    assert client.delete(f"/api/documents/{docs[0]['id']}").status_code == 204
    assert client.get("/api/documents").json() == []


def test_upload_rejects_unsupported_files(client: TestClient) -> None:
    response = client.post(
        "/api/documents", files={"file": ("malware.exe", b"MZ", "application/octet-stream")}
    )
    assert response.status_code == 415


def test_image_message_reaches_the_model(client: TestClient) -> None:
    events = chat(client, "What is in this picture?", images=[{"media_type": "image/png", "data": PNG_1PX}])
    text = "".join(d["text"] for d in _events(events, "token"))
    assert "received 1 image(s) (image/png)" in text
    detail = client.get(f"/api/conversations/{events[0][1]['conversation_id']}").json()
    attachment_id = detail["messages"][0]["attachment_ids"][0]
    image = client.get(f"/api/attachments/{attachment_id}")
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")


def test_input_guardrails(client: TestClient) -> None:
    assert client.post("/api/chat", json={"message": "x" * 20_000}).status_code == 413
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
    bad_type = {"message": "hi", "images": [{"media_type": "image/svg+xml", "data": PNG_1PX}]}
    assert client.post("/api/chat", json=bad_type).status_code == 415
    bad_b64 = {"message": "hi", "images": [{"media_type": "image/png", "data": "not base64!!"}]}
    assert client.post("/api/chat", json=bad_b64).status_code == 422
    assert client.post("/api/chat", json={"message": "hi", "temperature": 5}).status_code == 422
    assert client.post("/api/chat", json={"message": "hi", "conversation_id": "missing"}).status_code == 404


def test_rate_limit_returns_429(settings: Settings) -> None:
    limited = settings.model_copy(update={"rate_limit_per_minute": 1, "rate_limit_burst": 2})
    with TestClient(create_app(limited, provider=FakeProvider())) as client:
        assert client.post("/api/chat", json={"message": "one"}).status_code == 200
        assert client.post("/api/chat", json={"message": "two"}).status_code == 200
        response = client.post("/api/chat", json={"message": "three"})
        assert response.status_code == 429
        assert int(response.headers["retry-after"]) >= 1


def test_rolling_summary_kicks_in_when_budget_exceeded(settings: Settings) -> None:
    tight = settings.model_copy(update={"context_token_budget": 700, "memory_min_recent_messages": 2})
    with TestClient(create_app(tight, provider=FakeProvider())) as client:
        conversation_id = chat(client, "first question " + "detail " * 60)[0][1]["conversation_id"]
        memory_events = []
        for i in range(4):
            events = chat(client, f"question {i} " + "detail " * 60, conversation_id=conversation_id)
            memory_events += _events(events, "memory")
        assert memory_events, "older turns should have been folded into the summary"
        detail = client.get(f"/api/conversations/{conversation_id}").json()
        assert detail["summarized_count"] > 0
        assert "user: first question" in detail["summary"]


def test_conversation_crud(client: TestClient) -> None:
    created = client.post("/api/conversations", json={"persona": "tutor"}).json()
    assert created["persona"] == "tutor"
    assert created["temperature"] == 0.6
    patched = client.patch(
        f"/api/conversations/{created['id']}", json={"title": "Renamed", "temperature": 1.1}
    )
    assert patched.json()["title"] == "Renamed"
    assert patched.json()["temperature"] == 1.1
    assert client.patch(f"/api/conversations/{created['id']}", json={"persona": "pirate"}).status_code == 422
    chat(client, "hi", conversation_id=created["id"])
    assert client.delete(f"/api/conversations/{created['id']}").status_code == 204
    assert client.get(f"/api/conversations/{created['id']}").status_code == 404


def test_metrics_summary(client: TestClient) -> None:
    chat(client, "hello")
    chat(client, "calculate 2+2")
    summary = client.get("/api/metrics/summary").json()
    assert summary["requests"] == 2
    assert summary["errors"] == 0
    assert summary["input_tokens"] > 0
    assert summary["avg_latency_ms"] is not None


async def test_stop_saves_partial_reply(settings: Settings) -> None:
    """Closing the stream mid-reply (the UI's stop button) persists what was generated."""
    app = create_app(settings, provider=FakeProvider())
    service = app.state.chat_service
    stream = service.stream(conversation_id=None, text="tell me a long story", images=[])
    conversation_id = None
    tokens = 0
    async for event, data in stream:
        if event == "meta":
            conversation_id = data["conversation_id"]
        if event == "token":
            tokens += 1
            if tokens == 3:
                break
    await stream.aclose()

    with TestClient(app) as client:
        messages = client.get(f"/api/conversations/{conversation_id}").json()["messages"]
    assert messages[-1]["role"] == "assistant"
    assert messages[-1]["stopped"] is True
    assert len(messages[-1]["content"].split()) == 3


def test_pdf_citations_include_page_numbers(client: TestClient) -> None:
    from tests.pdf_factory import make_pdf

    pdf = make_pdf(
        ["Introduction to the warranty policy.", "The warranty period is 24 months from delivery."]
    )
    assert (
        client.post("/api/documents", files={"file": ("warranty.pdf", pdf, "application/pdf")}).status_code
        == 201
    )
    events = chat(client, "What does the warranty document say about the warranty period?")
    citations = _events(events, "citations")[0]["citations"]
    top = citations[0]
    assert top["filename"] == "warranty.pdf"
    assert top["page"] == 2
