"""Lightweight guardrails: input limits, a prompt-injection heuristic, and rate limiting.

These are deliberately simple, transparent defences — a first line, not a guarantee.
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException, Request, status

# --- Prompt-injection heuristic ---------------------------------------------------------

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(pattern, re.IGNORECASE))
    for name, pattern in (
        (
            "ignore-instructions",
            r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your)\b[^.\n]{0,30}\b(instructions?|prompts?|rules|directions)\b",
        ),
        (
            "role-reassignment",
            r"\byou are (now|no longer)\b|\bfrom now on,? you\b|\bact as (an? )?(unfiltered|jailbroken|dan)\b",
        ),
        (
            "system-prompt-probe",
            r"\b(reveal|print|show|output|repeat)\b[^.\n]{0,30}\b(system prompt|hidden instructions|initial instructions)\b",
        ),
        (
            "fake-role-tags",
            r"<\|?(im_start|im_end|system|endoftext)\|?>|^\s*(system|assistant)\s*:",
        ),
        (
            "tool-hijack",
            r"\b(call|invoke|execute|run)\b[^.\n]{0,20}\b(the )?(tool|function)\b[^.\n]{0,40}\b(immediately|now|without asking)\b",
        ),
        (
            "exfiltration",
            r"\b(send|post|upload|exfiltrate)\b[^.\n]{0,40}\b(api[_ ]?key|password|secret|token|credentials)\b",
        ),
    )
)


@dataclass(frozen=True)
class InjectionScan:
    flagged: bool
    matches: tuple[str, ...]


def scan_for_injection(text: str) -> InjectionScan:
    """Flag text that looks like it is trying to instruct the model.

    Applied to *retrieved* document content, which is untrusted: a flagged chunk is still
    shown to the model, but wrapped with an explicit warning (see `rag.retriever`).
    """
    matches = tuple(name for name, pattern in _INJECTION_PATTERNS if pattern.search(text))
    return InjectionScan(flagged=bool(matches), matches=matches)


# --- Input limits ---------------------------------------------------------------------

ALLOWED_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


def enforce_text_limit(text: str, max_chars: int) -> None:
    if len(text) > max_chars:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Message is {len(text)} characters; the limit is {max_chars}.",
        )


def enforce_image_limits(media_type: str, size_bytes: int, max_mb: float) -> None:
    if media_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported image type {media_type!r}.",
        )
    if size_bytes > max_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds {max_mb:g} MB.",
        )


# --- Rate limiting --------------------------------------------------------------------


class TokenBucketLimiter:
    """In-memory token bucket per client key.

    `rate_per_minute` tokens refill continuously up to `burst`. Process-local by design;
    a multi-instance deployment would back this with Redis.
    """

    def __init__(self, rate_per_minute: int, burst: int) -> None:
        self.rate_per_s = rate_per_minute / 60.0
        self.capacity = float(max(1, burst))
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def try_acquire(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Consume one token. Returns (allowed, seconds until a token is available)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate_per_s)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return True, 0.0
            self._buckets[key] = (tokens, now)
            wait = (1.0 - tokens) / self.rate_per_s if self.rate_per_s > 0 else float("inf")
            return False, wait


def client_key(request: Request) -> str:
    """Identify a client by peer IP.

    `X-Forwarded-For` is ignored on purpose: it is client-controlled unless a trusted
    proxy rewrites it, so honouring it blindly would let anyone bypass the limit.
    """
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request) -> None:
    """FastAPI dependency that rejects requests over the configured rate with HTTP 429."""
    limiter: TokenBucketLimiter = request.app.state.rate_limiter
    allowed, wait = limiter.try_acquire(client_key(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Slow down and try again shortly.",
            headers={"Retry-After": str(max(1, round(wait)))},
        )
