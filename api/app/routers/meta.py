"""Health, client configuration, and observability summary endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlmodel import Session, col, select

from app.deps import get_session
from app.models import RequestLog
from app.personas import PERSONAS
from app.schemas import AppConfigOut, MetricsSummary, PersonaOut

router = APIRouter(prefix="/api", tags=["meta"])


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "provider": request.app.state.provider.name}


@router.get("/config", response_model=AppConfigOut)
def config(request: Request) -> AppConfigOut:
    """Everything the UI needs to render capability-aware controls."""
    state = request.app.state
    settings = state.settings
    return AppConfigOut(
        provider=state.provider.name,
        chat_model=state.provider.chat_model,
        fast_model=state.provider.fast_model,
        supports_temperature=state.provider.supports_temperature,
        supports_vision=state.provider.supports_vision,
        embedder=state.retriever.embedder.name,
        tools=state.registry.names,
        personas=[
            PersonaOut(
                id=p.id, name=p.name, description=p.description, default_temperature=p.default_temperature
            )
            for p in PERSONAS.values()
        ],
        limits={
            "max_input_chars": settings.max_input_chars,
            "max_upload_mb": settings.max_upload_mb,
            "max_image_mb": settings.max_image_mb,
            "max_images_per_message": settings.max_images_per_message,
            "rate_limit_per_minute": settings.rate_limit_per_minute,
            "context_token_budget": settings.context_token_budget,
        },
    )


@router.get("/metrics/summary", response_model=MetricsSummary)
def metrics_summary(session: Annotated[Session, Depends(get_session)], last: int = 500) -> MetricsSummary:
    """Aggregates over the most recent `last` chat requests."""
    rows = session.exec(
        select(RequestLog).order_by(col(RequestLog.created_at).desc()).limit(min(last, 5000))
    ).all()
    ok = [r for r in rows if r.status == "ok"]
    latencies = sorted(r.latency_ms for r in ok)
    ttfts = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    return MetricsSummary(
        requests=len(rows),
        errors=len(rows) - len(ok),
        input_tokens=sum(r.input_tokens for r in rows),
        output_tokens=sum(r.output_tokens for r in rows),
        cost_usd=round(sum(r.cost_usd or 0.0 for r in rows), 6),
        avg_latency_ms=round(sum(latencies) / len(latencies), 1) if latencies else None,
        p95_latency_ms=latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else None,
        avg_ttft_ms=round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
    )
