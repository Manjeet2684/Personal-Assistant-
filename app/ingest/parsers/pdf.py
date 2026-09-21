"""PDF parsing via pypdf. Text only: there is no OCR, so scanned PDFs yield
nothing and are reported as a parse failure rather than indexed as empty.
"""

from pathlib import Path

from pypdf import PdfReader

from app.ingest.chunkers.prose import split_prose
from app.models import ParsedChunk, ParsedDocument
from app.security import sanitize_text


def parse(path: Path) -> ParsedDocument:
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            from app.ingest.parsers import ParseError

            raise ParseError(f"PDF is encrypted: {exc}") from exc

    page_count = len(reader.pages)
    chunks: list[ParsedChunk] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = sanitize_text(page.extract_text() or "")
        for piece in split_prose(text):
            chunks.append(
                ParsedChunk(
                    text=piece,
                    source_kind="pdf",
                    page_start=page_number,
                    page_end=page_number,
                )
            )

    if not chunks:
        from app.ingest.parsers import ParseError

        raise ParseError(
            "No extractable text found. Scanned or image-only PDFs are not supported (no OCR)."
        )
    return ParsedDocument(chunks=chunks, page_count=page_count)
