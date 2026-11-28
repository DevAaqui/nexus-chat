"""Token-budgeted chunking with overlap that respects paragraph and sentence boundaries."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.llm.base import estimate_tokens
from app.rag.loaders import Page

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int | None
    ordinal: int


def _split_units(text: str, max_tokens: int, count: Callable[[str], int]) -> list[str]:
    """Split text into sentence-sized units, hard-splitting anything over `max_tokens`."""
    units: list[str] = []
    for paragraph in _PARAGRAPH.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        for sentence in _SENTENCE.split(paragraph):
            if count(sentence) <= max_tokens:
                units.append(sentence)
                continue
            words, current = sentence.split(" "), []
            for word in words:
                if current and count(" ".join([*current, word])) > max_tokens:
                    units.append(" ".join(current))
                    current = []
                current.append(word)
            if current:
                units.append(" ".join(current))
    return units


def chunk_pages(
    pages: list[Page],
    *,
    chunk_tokens: int = 300,
    overlap_tokens: int = 50,
    count: Callable[[str], int] = estimate_tokens,
) -> list[TextChunk]:
    """Greedily pack sentences into chunks of ~`chunk_tokens`.

    Each new chunk starts with the trailing sentences of the previous one (up to
    `overlap_tokens`) so facts spanning a boundary remain retrievable. Chunks never span
    PDF pages, which keeps page-level citations accurate.
    """
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")
    chunks: list[TextChunk] = []
    for page in pages:
        units = _split_units(page.text, chunk_tokens, count)
        current: list[str] = []
        current_tokens = 0
        for unit in units:
            unit_tokens = count(unit)
            if current and current_tokens + unit_tokens > chunk_tokens:
                chunks.append(TextChunk(" ".join(current), page.number, len(chunks)))
                # Seed the next chunk with an overlap tail from the one just closed.
                tail: list[str] = []
                tail_tokens = 0
                for prev in reversed(current):
                    t = count(prev)
                    if tail_tokens + t > overlap_tokens:
                        break
                    tail.insert(0, prev)
                    tail_tokens += t
                if tail_tokens + unit_tokens > chunk_tokens:
                    tail, tail_tokens = [], 0
                current, current_tokens = tail, tail_tokens
            current.append(unit)
            current_tokens += unit_tokens
        if current:
            chunks.append(TextChunk(" ".join(current), page.number, len(chunks)))
    return chunks
