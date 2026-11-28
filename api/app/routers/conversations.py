"""CRUD for conversations, plus attachment download."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlmodel import Session, col, delete, select

from app.deps import get_session
from app.models import Attachment, ChatMessage, Conversation
from app.personas import PERSONAS
from app.schemas import (
    ConversationCreate,
    ConversationDetail,
    ConversationOut,
    ConversationPatch,
    MessageOut,
)

router = APIRouter(prefix="/api", tags=["conversations"])
SessionDep = Annotated[Session, Depends(get_session)]


def _get(session: Session, conversation_id: str) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found.")
    return conversation


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(session: SessionDep, limit: int = 100) -> list[Conversation]:
    query = select(Conversation).order_by(col(Conversation.updated_at).desc()).limit(min(limit, 500))
    return list(session.exec(query))


@router.post("/conversations", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(body: ConversationCreate, session: SessionDep) -> Conversation:
    persona = body.persona if body.persona in PERSONAS else "assistant"
    conversation = Conversation(
        persona=persona,
        temperature=body.temperature
        if body.temperature is not None
        else PERSONAS[persona].default_temperature,
    )
    session.add(conversation)
    session.commit()
    return conversation


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, session: SessionDep) -> ConversationDetail:
    conversation = _get(session, conversation_id)
    messages = session.exec(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation_id)
        .order_by(col(ChatMessage.created_at))
    ).all()
    attachment_ids: dict[str, list[str]] = {}
    if messages:
        rows = session.exec(
            select(Attachment.id, Attachment.message_id).where(
                col(Attachment.message_id).in_([m.id for m in messages])
            )
        )
        for att_id, message_id in rows:
            attachment_ids.setdefault(message_id, []).append(att_id)
    return ConversationDetail(
        **conversation.model_dump(),
        messages=[
            MessageOut(**m.model_dump(), attachment_ids=attachment_ids.get(m.id, [])) for m in messages
        ],
    )


@router.patch("/conversations/{conversation_id}", response_model=ConversationOut)
def update_conversation(conversation_id: str, body: ConversationPatch, session: SessionDep) -> Conversation:
    conversation = _get(session, conversation_id)
    if body.title is not None:
        conversation.title = body.title
    if body.persona is not None:
        if body.persona not in PERSONAS:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Unknown persona {body.persona!r}.")
        conversation.persona = body.persona
    if body.temperature is not None:
        conversation.temperature = body.temperature
    session.add(conversation)
    session.commit()
    return conversation


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: str, session: SessionDep) -> Response:
    conversation = _get(session, conversation_id)
    message_ids = select(ChatMessage.id).where(ChatMessage.conversation_id == conversation_id)
    session.exec(delete(Attachment).where(col(Attachment.message_id).in_(message_ids)))
    session.exec(delete(ChatMessage).where(col(ChatMessage.conversation_id) == conversation_id))
    session.delete(conversation)
    session.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/attachments/{attachment_id}")
def get_attachment(attachment_id: str, session: SessionDep) -> Response:
    attachment = session.get(Attachment, attachment_id)
    if attachment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Attachment not found.")
    return Response(
        content=attachment.data,
        media_type=attachment.media_type,
        headers={"Cache-Control": "private, max-age=86400"},
    )
