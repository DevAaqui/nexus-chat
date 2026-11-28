"""FastAPI application factory.

Run with: `uvicorn app.main:create_app --factory`.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.db import make_engine
from app.guardrails import TokenBucketLimiter
from app.llm import LLMProvider, create_provider
from app.rag.embeddings import Embedder, create_embedder
from app.rag.retriever import Retriever
from app.rag.store import VectorStore
from app.routers import chat, conversations, documents, meta
from app.services.chat import ChatService
from app.tools import default_registry


def create_app(
    settings: Settings | None = None,
    *,
    provider: LLMProvider | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Wire up services. `provider` / `embedder` can be injected (tests use fakes)."""
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    engine = make_engine(settings.database_url)
    llm = provider or create_provider(settings)
    store = VectorStore(engine)
    retriever = Retriever(
        store,
        embedder or create_embedder(settings),
        chunk_tokens=settings.chunk_size_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
    )
    registry = default_registry()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await llm.aclose()
        engine.dispose()

    app = FastAPI(
        title="Nexus Chat API",
        version="0.1.0",
        description="Provider-agnostic LLM chat with streaming, tools, RAG, memory and observability.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.provider = llm
    app.state.retriever = retriever
    app.state.registry = registry
    app.state.rate_limiter = TokenBucketLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst)
    app.state.chat_service = ChatService(
        provider=llm, registry=registry, retriever=retriever, engine=engine, settings=settings
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in (meta.router, conversations.router, chat.router, documents.router):
        app.include_router(router)
    return app
