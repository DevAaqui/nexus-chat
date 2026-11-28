"""Conversation memory: a token-budgeted sliding window plus a rolling summary.

Each request we walk the history backwards, keeping the newest messages until the token
budget is spent (always keeping at least `min_recent`). Anything older that has not yet
been summarised is folded into a running summary by the cheap model, and the summary is
injected into the system prompt. The cut point only moves forward, so each message is
summarised at most once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from app.llm.base import ChatRequest, LLMProvider, Message, Usage, estimate_tokens

#: Rough per-message overhead (role markers, separators) in tokens.
MESSAGE_OVERHEAD_TOKENS = 4
#: Flat budgeting estimate per image; real cost depends on resolution and provider.
IMAGE_TOKEN_ESTIMATE = 800

SUMMARY_HEADER = "Summary of earlier conversation"

SUMMARY_SYSTEM_PROMPT = (
    "You maintain a running summary of a conversation between a user and an AI assistant. "
    "Merge the previous summary with the new messages into one concise summary of at most "
    "200 words. Keep facts, decisions, names, numbers and open questions; drop pleasantries. "
    "Write in the third person. Output only the summary."
)


def message_tokens(message: Message, count: Callable[[str], int] = estimate_tokens) -> int:
    """Estimated tokens a message contributes to the prompt."""
    tokens = count(message.content) + MESSAGE_OVERHEAD_TOKENS
    tokens += IMAGE_TOKEN_ESTIMATE * len(message.images)
    for call in message.tool_calls:
        tokens += count(call.name) + count(str(call.arguments))
    for result in message.tool_results:
        tokens += count(result.content)
    return tokens


@dataclass
class MemoryPlan:
    """The outcome of fitting a conversation into the budget."""

    window: list[Message]
    to_summarize: list[Message]
    summarized_count: int
    window_tokens: int


def plan_context(
    history: list[Message],
    *,
    summarized_count: int,
    budget_tokens: int,
    min_recent: int,
    count: Callable[[str], int] = estimate_tokens,
) -> MemoryPlan:
    """Choose which messages stay verbatim and which get folded into the summary.

    `history` is the full ordered conversation including the new user message.
    `summarized_count` is how many of its oldest messages are already in the summary.
    """
    pending = history[summarized_count:]
    kept: list[Message] = []
    total = 0
    for message in reversed(pending):
        cost = message_tokens(message, count)
        if len(kept) >= min_recent and total + cost > budget_tokens:
            break
        kept.append(message)
        total += cost
    kept.reverse()

    # Providers expect the visible history to start with a user turn.
    while len(kept) > 1 and kept[0].role != "user":
        total -= message_tokens(kept.pop(0), count)

    cut = len(pending) - len(kept)
    return MemoryPlan(
        window=kept,
        to_summarize=pending[:cut],
        summarized_count=summarized_count + cut,
        window_tokens=total,
    )


def format_transcript(messages: list[Message]) -> str:
    lines = []
    for m in messages:
        text = " ".join(m.content.split())
        if m.images:
            text += f" [attached {len(m.images)} image(s)]"
        lines.append(f"{m.role}: {text}")
    return "\n".join(lines)


async def update_summary(
    provider: LLMProvider, previous_summary: str, new_messages: list[Message]
) -> tuple[str, Usage]:
    """Fold `new_messages` into `previous_summary` using the provider's cheap model."""
    prompt = (
        f"Previous summary:\n{previous_summary or '(none)'}\n\n"
        f"New messages:\n{format_transcript(new_messages)}"
    )
    turn = await provider.complete(
        ChatRequest(
            messages=[Message(role="user", content=prompt)],
            system=SUMMARY_SYSTEM_PROMPT,
            max_tokens=1024,
            fast=True,
        )
    )
    return turn.text.strip(), turn.usage


def system_with_summary(system: str, summary: str) -> str:
    """Append the rolling summary to the system prompt, clearly delimited."""
    if not summary:
        return system
    return f"{system}\n\n<conversation_summary>\n{SUMMARY_HEADER}:\n{summary}\n</conversation_summary>"
