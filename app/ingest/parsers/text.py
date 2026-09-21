from pathlib import Path

from app.ingest.chunkers.prose import split_prose
from app.models import ParsedChunk, ParsedDocument
from app.security import sanitize_text


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse(path: Path) -> ParsedDocument:
    text = sanitize_text(read_text(path))
    chunks = [ParsedChunk(text=piece, source_kind="prose") for piece in split_prose(text)]
    return ParsedDocument(chunks=chunks)
