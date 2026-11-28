"""Request/response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ImageIn(BaseModel):
    media_type: str = Field(examples=["image/png"])
    #: Base64 payload, with or without a `data:` URL prefix.
    data: str


class ChatIn(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=0)
    images: list[ImageIn] = Field(default_factory=list)
    persona: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    tools_enabled: bool = True


class ConversationCreate(BaseModel):
    persona: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ConversationPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    persona: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ConversationOut(BaseModel):
    id: str
    title: str
    tags: list[str]
    persona: str
    temperature: float
    summary: str
    summarized_count: int
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    tool_calls: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    metrics: dict[str, Any] | None
    stopped: bool
    attachment_ids: list[str]
    created_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class DocumentOut(BaseModel):
    id: str
    filename: str
    media_type: str
    size_bytes: int
    num_chunks: int
    embedder: str
    searchable: bool
    created_at: datetime


class SearchHitOut(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    score: float
    text: str
    flagged: bool


class PersonaOut(BaseModel):
    id: str
    name: str
    description: str
    default_temperature: float


class AppConfigOut(BaseModel):
    provider: str
    chat_model: str
    fast_model: str
    supports_temperature: bool
    supports_vision: bool
    embedder: str
    tools: list[str]
    personas: list[PersonaOut]
    limits: dict[str, float | int]


class MetricsSummary(BaseModel):
    requests: int
    errors: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    avg_latency_ms: float | None
    p95_latency_ms: int | None
    avg_ttft_ms: float | None
