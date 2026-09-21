from pathlib import Path

from app.ingest.chunkers.markdown import chunk_markdown
from app.ingest.parsers.text import read_text
from app.models import ParsedDocument
from app.security import sanitize_text


def parse(path: Path) -> ParsedDocument:
    text = sanitize_text(read_text(path))
    return ParsedDocument(chunks=chunk_markdown(text))
