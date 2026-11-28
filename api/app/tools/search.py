"""`search_documents`: the agent's bridge into the RAG store."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.rag.retriever import format_hits
from app.tools.registry import Tool, ToolContext


class SearchDocumentsArgs(BaseModel):
    query: str = Field(
        min_length=1, max_length=500, description="What to look for in the user's uploaded documents."
    )
    top_k: int = Field(default=4, ge=1, le=10, description="How many passages to return.")


class SearchDocumentsTool(Tool):
    name = "search_documents"
    description = (
        "Search the user's uploaded documents (PDF, TXT, MD) and return the most relevant "
        "passages with source and page. Use whenever the user asks about their files or the "
        "answer may be in them. Cite passages as [n]."
    )
    Args = SearchDocumentsArgs

    async def run(self, args: SearchDocumentsArgs, ctx: ToolContext) -> str:
        if ctx.retriever is None:
            return "Document search is not available."
        hits = await ctx.retriever.retrieve(args.query, top_k=args.top_k)
        # Number citations consecutively across every search in the request.
        known = {c["chunk_id"]: c["index"] for c in ctx.citations}
        fresh = [h for h in hits if h.chunk_id not in known]
        start = len(ctx.citations) + 1
        for offset, hit in enumerate(fresh):
            ctx.citations.append(
                {
                    "index": start + offset,
                    "chunk_id": hit.chunk_id,
                    "document_id": hit.document_id,
                    "filename": hit.filename,
                    "page": hit.page,
                    "score": hit.score,
                    "snippet": hit.text[:400],
                    "flagged": hit.flagged,
                }
            )
        if not fresh and hits:
            indices = ", ".join(f"[{known[h.chunk_id]}]" for h in hits)
            return f"These passages were already returned earlier in this turn: {indices}."
        return format_hits(fresh, start_index=start)
