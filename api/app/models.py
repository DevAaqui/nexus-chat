"""SQLModel tables: conversations, messages, attachments, documents, chunks, request logs."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Column, LargeBinary
from sqlmodel import Field, SQLModel


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(UTC)


class Conversation(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    title: str = "New conversation"
    tags: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    persona: str = "assistant"
    temperature: float = 0.7
    #: Rolling summary of messages that fell out of the context window.
    summary: str = ""
    #: Number of oldest messages already folded into `summary`.
    summarized_count: int = 0
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now, index=True)


class ChatMessage(SQLModel, table=True):
    """A persisted user or assistant message (tool calls are stored inline on the assistant)."""

    __tablename__ = "message"

    id: str = Field(default_factory=_uuid, primary_key=True)
    conversation_id: str = Field(foreign_key="conversation.id", index=True)
    role: str
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    citations: list[dict[str, Any]] = Field(default_factory=list, sa_column=Column(JSON))
    metrics: dict[str, Any] | None = Field(default=None, sa_column=Column(JSON))
    stopped: bool = False
    created_at: datetime = Field(default_factory=_now, index=True)


class Attachment(SQLModel, table=True):
    """An image attached to a user message."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    message_id: str = Field(foreign_key="message.id", index=True)
    media_type: str
    data: bytes = Field(sa_column=Column(LargeBinary))


class Document(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    filename: str
    media_type: str
    size_bytes: int
    num_chunks: int = 0
    embedder: str
    created_at: datetime = Field(default_factory=_now)


class Chunk(SQLModel, table=True):
    id: str = Field(default_factory=_uuid, primary_key=True)
    document_id: str = Field(foreign_key="document.id", index=True)
    ordinal: int
    text: str
    page: int | None = None
    #: float32 vector, L2-normalised, stored as raw bytes.
    embedding: bytes = Field(sa_column=Column(LargeBinary))
    flagged: bool = False


class RequestLog(SQLModel, table=True):
    """One row per chat request for observability."""

    id: str = Field(default_factory=_uuid, primary_key=True)
    conversation_id: str | None = Field(default=None, index=True)
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: int = 0
    ttft_ms: int | None = None
    tool_calls: int = 0
    status: str = "ok"
    created_at: datetime = Field(default_factory=_now, index=True)
