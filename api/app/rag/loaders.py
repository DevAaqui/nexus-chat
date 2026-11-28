"""Turn uploaded files into page-level text."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
}


@dataclass(frozen=True)
class Page:
    text: str
    #: 1-based page number for PDFs; None for plain text.
    number: int | None = None


class UnsupportedDocumentError(ValueError):
    pass


def detect_media_type(filename: str) -> str:
    ext = PurePath(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(f"Unsupported file type {ext or '(none)'}; upload PDF, TXT or MD.")
    return SUPPORTED_EXTENSIONS[ext]


def load_pages(filename: str, data: bytes) -> list[Page]:
    """Extract text from a PDF (per page) or a UTF-8 text/markdown file."""
    media_type = detect_media_type(filename)
    if media_type == "application/pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [
                Page(text=(p.extract_text() or "").strip(), number=i + 1) for i, p in enumerate(reader.pages)
            ]
        except PdfReadError as exc:
            raise UnsupportedDocumentError(f"Could not read PDF: {exc}") from exc
        pages = [p for p in pages if p.text]
        if not pages:
            raise UnsupportedDocumentError("PDF has no extractable text (scanned PDFs need OCR).")
        return pages
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        raise UnsupportedDocumentError("File is empty.")
    return [Page(text=text)]
