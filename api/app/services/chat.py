"""Orchestrates one chat request: persistence -> memory -> agent loop -> metrics -> title.

`ChatService.stream` is an async generator of `(event, data)` pairs that the router
serialises as Server-Sent Events.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine
from sqlmodel import Session, col, select

from app.config import Settings
from app.llm.base import ImagePart, LLMProvider, Message, ProviderError, TextDelta, Usage
from app.memory import plan_context, system_with_summary, update_summary
from app.models import Attachment, ChatMessage, Conversation, RequestLog
from app.observability import RequestMetrics, RequestTimer, estimate_cost
from app.personas import PERSONAS, system_prompt
from app.rag.retriever import Retriever
from app.services.agent import AgentDone, ToolCallFinished, ToolCallStarted, run_agent
from app.services.titles import generate_title
from app.tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "New conversation"
TOOL_TRAILER_CHARS = 300

SSEEvent = tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class IncomingImage:
    media_type: str
    data: bytes


def _to_llm_message(message: ChatMessage, images: list[Attachment]) -> Message:
    """Rebuild a model-facing message from a persisted one.

    Earlier turns' tool calls are not replayed verbatim (that would require every
    provider's exact wire format); instead a compact trailer records what tools returned.
    """
    content = message.content
    if message.role == "assistant" and message.tool_calls:
        trailer = "; ".join(
            f"{tc['name']}({tc.get('arguments', {})}) -> {str(tc.get('result', ''))[:120]}"
            for tc in message.tool_calls
        )
        content = f"{content}\n\n[Tools used this turn: {trailer[:TOOL_TRAILER_CHARS]}]".strip()
    if message.stopped:
        content = f"{content}\n\n[Response interrupted by the user]".strip()
    return Message(
        role="user" if message.role == "user" else "assistant",
        content=content,
        images=[ImagePart(a.media_type, base64.b64encode(a.data).decode()) for a in images],
    )


class ChatService:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        registry: ToolRegistry,
        retriever: Retriever,
        engine: Engine,
        settings: Settings,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.retriever = retriever
        self.engine = engine
        self.settings = settings

    # -- persistence helpers ----------------------------------------------------------
    def _get_or_create_conversation(
        self, session: Session, conversation_id: str | None, persona: str | None, temperature: float | None
    ) -> Conversation:
        conversation = session.get(Conversation, conversation_id) if conversation_id else None
        if conversation_id and conversation is None:
            raise LookupError(f"Conversation {conversation_id} not found")
        if conversation is None:
            persona_id = persona if persona in PERSONAS else "assistant"
            conversation = Conversation(
                persona=persona_id,
                temperature=temperature
                if temperature is not None
                else PERSONAS[persona_id].default_temperature,
            )
        if persona in PERSONAS:
            conversation.persona = persona
        if temperature is not None:
            conversation.temperature = temperature
        conversation.updated_at = datetime.now(UTC)
        session.add(conversation)
        session.flush()  # tables have no ORM relationships, so persist the parent first
        return conversation

    def _load_history(self, session: Session, conversation_id: str) -> list[Message]:
        rows = session.exec(
            select(ChatMessage)
            .where(ChatMessage.conversation_id == conversation_id)
            .order_by(col(ChatMessage.created_at))
        ).all()
        ids = [m.id for m in rows]
        attachments: dict[str, list[Attachment]] = {}
        if ids:
            for att in session.exec(select(Attachment).where(col(Attachment.message_id).in_(ids))):
                attachments.setdefault(att.message_id, []).append(att)
        return [
            _to_llm_message(m, attachments.get(m.id, [])) for m in rows if m.content or m.id in attachments
        ]

    def _save_assistant(
        self,
        conversation_id: str,
        text: str,
        tool_runs: list[dict[str, Any]],
        citations: list[dict[str, Any]],
        metrics: dict[str, Any] | None,
        *,
        stopped: bool = False,
    ) -> str:
        with Session(self.engine) as session:
            message = ChatMessage(
                conversation_id=conversation_id,
                role="assistant",
                content=text,
                tool_calls=tool_runs,
                citations=citations,
                metrics=metrics,
                stopped=stopped,
            )
            session.add(message)
            session.commit()
            return message.id

    def _log_request(self, conversation_id: str, metrics: RequestMetrics, status: str) -> None:
        with Session(self.engine) as session:
            session.add(
                RequestLog(
                    conversation_id=conversation_id,
                    provider=metrics.provider,
                    model=metrics.model,
                    input_tokens=metrics.input_tokens,
                    output_tokens=metrics.output_tokens,
                    cost_usd=metrics.cost_usd,
                    latency_ms=metrics.latency_ms,
                    ttft_ms=metrics.ttft_ms,
                    tool_calls=metrics.tool_calls,
                    status=status,
                )
            )
            session.commit()

    def _metrics(
        self, timer: RequestTimer, usage: Usage, model: str, tool_calls: int, model_calls: int
    ) -> RequestMetrics:
        return RequestMetrics(
            provider=self.provider.name,
            model=model,
            latency_ms=timer.latency_ms,
            ttft_ms=timer.ttft_ms,
            input_tokens=usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=estimate_cost(
                model, usage, provider=self.provider.name, overrides=self.settings.pricing_overrides
            ),
            tool_calls=tool_calls,
            model_calls=model_calls,
        )

    # -- main entry point ---------------------------------------------------------------
    async def stream(
        self,
        *,
        conversation_id: str | None,
        text: str,
        images: list[IncomingImage],
        persona: str | None = None,
        temperature: float | None = None,
        tools_enabled: bool = True,
    ) -> AsyncIterator[SSEEvent]:
        timer = RequestTimer()
        settings = self.settings

        with Session(self.engine, expire_on_commit=False) as session:
            conversation = self._get_or_create_conversation(session, conversation_id, persona, temperature)
            user_message = ChatMessage(conversation_id=conversation.id, role="user", content=text)
            session.add(user_message)
            session.flush()
            for image in images:
                session.add(
                    Attachment(message_id=user_message.id, media_type=image.media_type, data=image.data)
                )
            session.commit()
            history = self._load_history(session, conversation.id)
            is_first_exchange = len(history) == 1

        yield (
            "meta",
            {
                "conversation_id": conversation.id,
                "user_message_id": user_message.id,
                "provider": self.provider.name,
                "model": self.provider.chat_model,
            },
        )

        # --- Memory: sliding window + rolling summary ---------------------------------
        base_system = system_prompt(conversation.persona)
        count = self.provider.count_tokens
        budget = max(settings.context_token_budget - count(base_system) - count(conversation.summary), 256)
        plan = plan_context(
            history,
            summarized_count=conversation.summarized_count,
            budget_tokens=budget,
            min_recent=settings.memory_min_recent_messages,
            count=count,
        )
        usage_total = Usage()
        model_calls = 0
        if plan.to_summarize:
            try:
                summary, summary_usage = await update_summary(
                    self.provider, conversation.summary, plan.to_summarize
                )
                usage_total = usage_total + summary_usage
                model_calls += 1
                with Session(self.engine) as session:
                    stored = session.get(Conversation, conversation.id)
                    assert stored is not None
                    stored.summary = summary
                    stored.summarized_count = plan.summarized_count
                    session.add(stored)
                    session.commit()
                conversation.summary = summary
                yield (
                    "memory",
                    {
                        "summarized_messages": len(plan.to_summarize),
                        "total_summarized": plan.summarized_count,
                        "window_messages": len(plan.window),
                    },
                )
            except ProviderError as exc:
                # Degrade gracefully: keep going with the window alone.
                logger.warning("Summary update failed: %s", exc)

        system = system_with_summary(base_system, conversation.summary)

        # --- Agent loop ------------------------------------------------------------------
        ctx = ToolContext(retriever=self.retriever)
        text_parts: list[str] = []
        tool_runs: list[dict[str, Any]] = []
        temp = conversation.temperature if self.provider.supports_temperature else None
        done: AgentDone | None = None
        status = "ok"
        try:
            async for event in run_agent(
                self.provider,
                messages=plan.window,
                system=system,
                registry=self.registry,
                ctx=ctx,
                tools_enabled=tools_enabled,
                temperature=temp,
                max_tokens=settings.max_output_tokens,
                max_iterations=settings.max_tool_iterations,
            ):
                if isinstance(event, TextDelta):
                    timer.mark_first_token()
                    text_parts.append(event.text)
                    yield "token", {"text": event.text}
                elif isinstance(event, ToolCallStarted):
                    timer.mark_first_token()
                    yield (
                        "tool_call",
                        {"id": event.call.id, "name": event.call.name, "arguments": event.call.arguments},
                    )
                elif isinstance(event, ToolCallFinished):
                    record = {
                        "id": event.call.id,
                        "name": event.call.name,
                        "arguments": event.call.arguments,
                        "result": event.result.content,
                        "is_error": event.result.is_error,
                    }
                    tool_runs.append(record)
                    yield "tool_result", record
                else:
                    done = event
        except ProviderError as exc:
            status = "error"
            yield "error", {"message": str(exc)}
        except (asyncio.CancelledError, GeneratorExit):
            # Client pressed "stop" or disconnected: keep what was generated so far.
            partial = "".join(text_parts)
            if partial or tool_runs:
                self._save_assistant(conversation.id, partial, tool_runs, ctx.citations, None, stopped=True)
            stopped = self._metrics(timer, usage_total, self.provider.chat_model, len(tool_runs), model_calls)
            self._log_request(conversation.id, stopped, "stopped")
            raise

        if done is None:
            partial = "".join(text_parts)
            if partial or tool_runs:
                self._save_assistant(conversation.id, partial, tool_runs, ctx.citations, None, stopped=True)
            metrics = self._metrics(timer, usage_total, self.provider.chat_model, len(tool_runs), model_calls)
            self._log_request(conversation.id, metrics, status)
            yield "done", {"assistant_message_id": None}
            return

        usage_total = usage_total + done.usage
        model_calls += done.model_calls
        if ctx.citations:
            yield "citations", {"citations": ctx.citations}

        # --- Title + tags via structured output (first exchange only) -----------------
        title_payload: dict[str, Any] | None = None
        if is_first_exchange and conversation.title == DEFAULT_TITLE:
            try:
                result = await generate_title(self.provider, text, done.text)
                usage_total = usage_total + result.usage
                model_calls += 1
                title_payload = {"title": result.value.title, "tags": result.value.tags}
                with Session(self.engine) as session:
                    stored = session.get(Conversation, conversation.id)
                    assert stored is not None
                    stored.title, stored.tags = result.value.title, result.value.tags
                    session.add(stored)
                    session.commit()
            except (ProviderError, ValueError) as exc:
                logger.warning("Title generation failed: %s", exc)

        metrics = self._metrics(timer, usage_total, done.model, len(tool_runs), model_calls)
        metrics.log(conversation.id)
        self._log_request(conversation.id, metrics, status)
        assistant_id = self._save_assistant(
            conversation.id, done.text, tool_runs, ctx.citations, metrics.as_dict()
        )
        yield "usage", metrics.as_dict()
        if title_payload:
            yield "title", title_payload
        yield "done", {"assistant_message_id": assistant_id}
