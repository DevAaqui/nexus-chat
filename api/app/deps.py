"""FastAPI dependencies that read shared services from `app.state`."""

from __future__ import annotations

from collections.abc import Iterator

from fastapi import Request
from sqlmodel import Session

from app.config import Settings
from app.rag.retriever import Retriever
from app.services.chat import ChatService


def get_session(request: Request) -> Iterator[Session]:
    with Session(request.app.state.engine, expire_on_commit=False) as session:
        yield session


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat_service


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever
