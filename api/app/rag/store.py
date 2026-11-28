"""Zero-infrastructure vector store: vectors live in SQLite, search is a numpy dot product.

Brute-force cosine search over an in-memory matrix is exact and fast for the scale of a
personal document library (tens of thousands of chunks). The matrix is cached and rebuilt
only when documents are added or removed.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from sqlalchemy import Engine
from sqlmodel import Session, col, delete, select

from app.models import Chunk, Document


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    page: int | None
    score: float
    flagged: bool


@dataclass(frozen=True)
class NewChunk:
    text: str
    page: int | None
    ordinal: int
    flagged: bool


class VectorStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[np.ndarray, list[str]]] = {}

    def _invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    def add_document(
        self,
        *,
        filename: str,
        media_type: str,
        size_bytes: int,
        embedder: str,
        chunks: list[NewChunk],
        vectors: np.ndarray,
    ) -> Document:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must align")
        document = Document(
            filename=filename,
            media_type=media_type,
            size_bytes=size_bytes,
            num_chunks=len(chunks),
            embedder=embedder,
        )
        with Session(self.engine, expire_on_commit=False) as session:
            session.add(document)
            session.flush()
            session.add_all(
                Chunk(
                    document_id=document.id,
                    ordinal=c.ordinal,
                    text=c.text,
                    page=c.page,
                    flagged=c.flagged,
                    embedding=np.asarray(v, dtype=np.float32).tobytes(),
                )
                for c, v in zip(chunks, vectors, strict=True)
            )
            session.commit()
        self._invalidate()
        return document

    def list_documents(self) -> list[Document]:
        with Session(self.engine) as session:
            return list(session.exec(select(Document).order_by(col(Document.created_at).desc())))

    def delete_document(self, document_id: str) -> bool:
        with Session(self.engine) as session:
            document = session.get(Document, document_id)
            if document is None:
                return False
            session.exec(delete(Chunk).where(col(Chunk.document_id) == document_id))
            session.delete(document)
            session.commit()
        self._invalidate()
        return True

    def _matrix(self, embedder: str) -> tuple[np.ndarray, list[str]]:
        with self._lock:
            cached = self._cache.get(embedder)
            if cached is not None:
                return cached
            with Session(self.engine) as session:
                rows = session.exec(
                    select(Chunk.id, Chunk.embedding)
                    .join(Document, col(Document.id) == col(Chunk.document_id))
                    .where(Document.embedder == embedder)
                ).all()
            ids = [r[0] for r in rows]
            matrix = (
                np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                if rows
                else np.zeros((0, 0), dtype=np.float32)
            )
            self._cache[embedder] = (matrix, ids)
            return matrix, ids

    def search(
        self, query: np.ndarray, *, embedder: str, top_k: int, min_score: float = 0.0
    ) -> list[SearchHit]:
        """Return the `top_k` chunks most similar to the (normalised) `query` vector."""
        matrix, ids = self._matrix(embedder)
        if not ids:
            return []
        scores = matrix @ np.asarray(query, dtype=np.float32)
        k = min(top_k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]
        ranked = [int(i) for i in top[np.argsort(-scores[top])] if scores[i] >= min_score]
        if not ranked:
            return []
        wanted = {ids[i]: float(scores[i]) for i in ranked}
        with Session(self.engine) as session:
            rows = session.exec(
                select(Chunk, Document.filename)
                .join(Document, col(Document.id) == col(Chunk.document_id))
                .where(col(Chunk.id).in_(list(wanted)))
            ).all()
        hits = [
            SearchHit(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                text=chunk.text,
                page=chunk.page,
                score=round(wanted[chunk.id], 4),
                flagged=chunk.flagged,
            )
            for chunk, filename in rows
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)
