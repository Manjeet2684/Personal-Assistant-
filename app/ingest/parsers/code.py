from pathlib import Path

from app.ingest.chunkers.code import chunk_code
from app.ingest.parsers.text import read_text
from app.models import ParsedDocument
from app.security import sanitize_text


def parse(path: Path, ext: str, filename: str) -> ParsedDocument:
    text = sanitize_text(read_text(path))
    return ParsedDocument(chunks=chunk_code(text, ext, filename))
