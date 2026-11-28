"""Structured output: a schema-validated conversation title and topic tags."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from app.llm.base import ChatRequest, LLMProvider, Message, StructuredResult

TITLE_SYSTEM_PROMPT = (
    "You label chat conversations. Return a short, specific title (3 to 6 words, no quotes, "
    "no trailing punctuation) and 1 to 4 lowercase topical tags (single words or short "
    "hyphenated phrases)."
)


class ConversationMeta(BaseModel):
    """Title + tags. Constraints are enforced by normalising validators rather than JSON
    Schema keywords, so the same schema works across providers' structured-output modes."""

    title: str = Field(description="A 3-6 word title for the conversation.")
    tags: list[str] = Field(description="1-4 lowercase topical tags.")

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        value = value.strip().strip("\"'").rstrip(".!?:;")
        value = " ".join(value.split())
        if not value:
            raise ValueError("title must not be empty")
        return value[:80]

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for tag in value:
            tag = re.sub(r"[^a-z0-9\- ]", "", tag.lower()).strip().replace(" ", "-")[:24]
            if tag and tag not in cleaned:
                cleaned.append(tag)
        return cleaned[:4]


async def generate_title(
    provider: LLMProvider, user_text: str, assistant_text: str
) -> StructuredResult[ConversationMeta]:
    transcript = f"user: {user_text.strip()[:2000]}\nassistant: {assistant_text.strip()[:2000]}"
    request = ChatRequest(
        messages=[Message(role="user", content=f"Label this conversation:\n\n{transcript}")],
        system=TITLE_SYSTEM_PROMPT,
        max_tokens=1024,
        fast=True,
    )
    return await provider.generate_structured(request, ConversationMeta)
