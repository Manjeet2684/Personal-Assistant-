from pathlib import Path

from app.config import CODE_EXTENSIONS
from app.ingest.parsers import code as code_parser
from app.ingest.parsers import docx as docx_parser
from app.ingest.parsers import markdown as markdown_parser
from app.ingest.parsers import pdf as pdf_parser
from app.ingest.parsers import text as text_parser
from app.models import ParsedDocument


class ParseError(Exception):
    pass


def parse(path: Path, ext: str, filename: str) -> ParsedDocument:
    ext = ext.lower()
    try:
        if ext == ".pdf":
            return pdf_parser.parse(path)
        if ext in {".md", ".markdown"}:
            return markdown_parser.parse(path)
        if ext == ".docx":
            return docx_parser.parse(path)
        if ext in CODE_EXTENSIONS:
            return code_parser.parse(path, ext, filename)
        return text_parser.parse(path)
    except ParseError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as FAILED
        raise ParseError(f"{type(exc).__name__}: {exc}") from exc
