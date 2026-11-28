"""Provider-agnostic text embeddings.

All embedders return L2-normalised float32 matrices, so cosine similarity is a dot product.
The default `HashingEmbedder` needs no model download or network and is deterministic —
lexical rather than semantic, but good enough for keyword-heavy questions over a handful
of documents. Swap in OpenAI, Ollama or sentence-transformers for semantic retrieval.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

import httpx
import numpy as np

from app.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder(ABC):
    """Maps texts to unit-length vectors."""

    #: Stable identifier stored alongside vectors; changing models means re-indexing.
    name: str

    @abstractmethod
    async def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of L2-normalised vectors."""


class HashingEmbedder(Embedder):
    """Feature-hashed bag of unigrams + bigrams with sublinear TF and signed buckets."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, (1.0 if (value >> 63) & 1 else -1.0)

    def _vector(self, text: str) -> np.ndarray:
        tokens = _TOKEN.findall(text.lower())
        features = Counter(tokens)
        features.update(f"{a} {b}" for a, b in itertools.pairwise(tokens))
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature, tf in features.items():
            index, sign = self._bucket(feature)
            vec[index] += sign * (1.0 + math.log(tf))
        return vec

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise_rows(np.stack([self._vector(t) for t in texts]))


class OpenAIEmbedder(Embedder):
    def __init__(
        self, model: str, *, api_key: str | None, base_url: str | None, batch_size: int = 128
    ) -> None:
        import openai

        self.client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.batch_size = batch_size
        self.name = f"openai:{model}"

    async def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            response = await self.client.embeddings.create(
                model=self.model, input=texts[start : start + self.batch_size]
            )
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return _normalise_rows(np.array(rows))


class OllamaEmbedder(Embedder):
    def __init__(self, model: str, *, base_url: str, timeout: float = 120.0) -> None:
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self.model = model
        self.name = f"ollama:{model}"

    async def embed(self, texts: list[str]) -> np.ndarray:
        response = await self.client.post("/api/embed", json={"model": self.model, "input": texts})
        response.raise_for_status()
        return _normalise_rows(np.array(response.json()["embeddings"]))


class SentenceTransformerEmbedder(Embedder):
    """Local semantic embeddings (install with `uv sync --extra local-embeddings`)."""

    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "EMBEDDING_PROVIDER=sentence-transformers requires the 'local-embeddings' extra"
            ) from exc
        self.model: Any = SentenceTransformer(model)
        self.name = f"st:{model}"

    async def embed(self, texts: list[str]) -> np.ndarray:
        vectors = await asyncio.to_thread(self.model.encode, texts, normalize_embeddings=True)
        return _normalise_rows(vectors)


def create_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case "hashing":
            return HashingEmbedder(settings.hashing_embedding_dim)
        case "openai":
            return OpenAIEmbedder(
                settings.openai_embedding_model,
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
            )
        case "ollama":
            return OllamaEmbedder(settings.ollama_embedding_model, base_url=settings.ollama_base_url)
        case "sentence-transformers":
            return SentenceTransformerEmbedder(settings.sentence_transformers_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")  # pragma: no cover
