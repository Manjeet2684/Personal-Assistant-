from pathlib import Path

from app.ingest.chunkers.markdown import chunk_markdown
from app.models import ParsedDocument
from app.security import sanitize_text


def parse(path: Path) -> ParsedDocument:
    try:
        import docx  # type: ignore[import-not-found]
    except ImportError as exc:
        from app.ingest.parsers import ParseError

        raise ParseError("python-docx is not installed; .docx support unavailable.") from exc

    document = docx.Document(str(path))
    lines: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            lines.append("")
            continue
        style = (paragraph.style.name or "").lower()
        if style.startswith("heading"):
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            lines.append(f"\n{'#' * min(int(level), 6)} {text}\n")
        else:
            lines.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))

    # Headings are converted to Markdown so DOCX reuses the heading-aware chunker.
    text = sanitize_text("\n".join(lines))
    if not text.strip():
        from app.ingest.parsers import ParseError

        raise ParseError("No extractable text found in document.")
    return ParsedDocument(chunks=chunk_markdown(text))
