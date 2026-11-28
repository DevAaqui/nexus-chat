"""Document upload, listing, deletion and ad-hoc search for the RAG store."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, UploadFile, status

from app.config import Settings
from app.deps import get_retriever, get_settings_dep
from app.guardrails import rate_limit
from app.models import Document
from app.rag.loaders import UnsupportedDocumentError
from app.rag.retriever import Retriever
from app.schemas import DocumentOut, SearchHitOut

router = APIRouter(prefix="/api/documents", tags=["documents"])
RetrieverDep = Annotated[Retriever, Depends(get_retriever)]


def _out(document: Document, active_embedder: str) -> DocumentOut:
    return DocumentOut(**document.model_dump(), searchable=document.embedder == active_embedder)


@router.post(
    "", response_model=DocumentOut, status_code=status.HTTP_201_CREATED, dependencies=[Depends(rate_limit)]
)
async def upload_document(
    file: UploadFile,
    retriever: RetrieverDep,
    settings: Annotated[Settings, Depends(get_settings_dep)],
) -> DocumentOut:
    limit = int(settings.max_upload_mb * 1024 * 1024)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"File exceeds {settings.max_upload_mb:g} MB.")
    filename = (file.filename or "upload.txt").replace("/", "_").replace("\\", "_")[:200]
    try:
        document = await retriever.ingest(filename, data)
    except UnsupportedDocumentError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    return _out(document, retriever.embedder.name)


@router.get("", response_model=list[DocumentOut])
def list_documents(retriever: RetrieverDep) -> list[DocumentOut]:
    return [_out(d, retriever.embedder.name) for d in retriever.store.list_documents()]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, retriever: RetrieverDep) -> Response:
    if not retriever.store.delete_document(document_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/search", response_model=list[SearchHitOut])
async def search_documents(
    retriever: RetrieverDep,
    q: Annotated[str, Query(min_length=1, max_length=500)],
    k: Annotated[int, Query(ge=1, le=20)] = 4,
) -> list[SearchHitOut]:
    hits = await retriever.retrieve(q, top_k=k)
    return [SearchHitOut(**h.__dict__) for h in hits]
