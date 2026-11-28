"""`POST /api/chat`: streams a reply as Server-Sent Events."""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlmodel import Session

from app.config import Settings
from app.deps import get_chat_service, get_session, get_settings_dep
from app.guardrails import enforce_image_limits, enforce_text_limit, rate_limit
from app.models import Conversation
from app.schemas import ChatIn
from app.services.chat import ChatService, IncomingImage, SSEEvent

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


def format_sse(event: str, data: dict[str, object]) -> str:
    """Serialise one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _decode_images(body: ChatIn, settings: Settings) -> list[IncomingImage]:
    if len(body.images) > settings.max_images_per_message:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"At most {settings.max_images_per_message} images per message.",
        )
    images = []
    for image in body.images:
        payload = image.data.split(",", 1)[1] if image.data.startswith("data:") else image.data
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, "Image data is not valid base64."
            ) from exc
        enforce_image_limits(image.media_type, len(raw), settings.max_image_mb)
        images.append(IncomingImage(media_type=image.media_type, data=raw))
    return images


async def _event_stream(events: AsyncIterator[SSEEvent]) -> AsyncIterator[str]:
    async for name, data in events:
        yield format_sse(name, data)


@router.post("/chat", dependencies=[Depends(rate_limit)])
async def chat(
    body: ChatIn,
    service: Annotated[ChatService, Depends(get_chat_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    session: Annotated[Session, Depends(get_session)],
) -> StreamingResponse:
    """Stream the assistant's reply.

    Events: `meta`, `memory`, `token`, `tool_call`, `tool_result`, `citations`, `usage`,
    `title`, `error`, `done`. Closing the connection stops generation; the partial reply
    is saved and marked as stopped.
    """
    if not body.message.strip() and not body.images:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Message must not be empty.")
    enforce_text_limit(body.message, settings.max_input_chars)
    images = _decode_images(body, settings)
    if body.conversation_id and session.get(Conversation, body.conversation_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")

    events = service.stream(
        conversation_id=body.conversation_id,
        text=body.message,
        images=images,
        persona=body.persona,
        temperature=body.temperature,
        tools_enabled=body.tools_enabled,
    )
    return StreamingResponse(
        _event_stream(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
