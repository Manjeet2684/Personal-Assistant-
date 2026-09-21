"""Source-code chunking.

Cheap regex symbol detection, not an AST. Where a class/function boundary is
found the chunk follows it; otherwise the file is cut into overlapping line
windows. Either way every chunk keeps its line range so citations can point at
`File.java:42-88`.
"""

import re

from app.config import LANGUAGE_BY_EXTENSION
from app.models import ParsedChunk

WINDOW_LINES = 80
WINDOW_OVERLAP = 15
MAX_SYMBOL_LINES = 200
WHOLE_FILE_MAX_CHARS = 8000

_SYMBOL_PATTERNS: dict[str, re.Pattern[str]] = {
    "java": re.compile(
        r"^\s{0,8}(?:public|protected|private|static|final|abstract|sealed|\s)*"
        r"(?:class|interface|enum|record)\s+(\w+)"
    ),
    "python": re.compile(r"^(?:class|def|async def)\s+(\w+)"),
    "typescript": re.compile(
        r"^\s{0,4}(?:export\s+)?(?:default\s+)?(?:abstract\s+)?"
        r"(?:class|interface|enum|function|const|type)\s+(\w+)"
    ),
    "javascript": re.compile(
        r"^\s{0,4}(?:export\s+)?(?:default\s+)?(?:class|function|const)\s+(\w+)"
    ),
    "sql": re.compile(
        r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|INDEX|FUNCTION|PROCEDURE)\s+"
        r"[`\"\[]?(\w+)",
        re.IGNORECASE,
    ),
}
_SYMBOL_PATTERNS["tsx"] = _SYMBOL_PATTERNS["typescript"]

# Structured config files are keyed by top-level key rather than by symbol.
_STRUCTURED = {"yaml", "json", "xml", "properties", "html", "css"}


def chunk_code(text: str, ext: str, filename: str) -> list[ParsedChunk]:
    language = LANGUAGE_BY_EXTENSION.get(ext, "text")
    lines = text.splitlines()
    if not lines:
        return []

    if len(text) <= WHOLE_FILE_MAX_CHARS:
        return [
            _chunk(text, 1, len(lines), language, _file_symbol(lines, language, filename))
        ]

    if language in _STRUCTURED:
        return _window_chunks(lines, language, None)

    spans = _symbol_spans(lines, language)
    if not spans:
        return _window_chunks(lines, language, None)

    chunks: list[ParsedChunk] = []
    for name, start, end in spans:
        if end - start + 1 > MAX_SYMBOL_LINES:
            chunks.extend(_window_chunks(lines, language, name, offset=start - 1, until=end))
            continue
        body = "\n".join(lines[start - 1 : end])
        if body.strip():
            chunks.append(_chunk(body, start, end, language, name))
    return chunks


def _file_symbol(lines: list[str], language: str, filename: str) -> str | None:
    pattern = _SYMBOL_PATTERNS.get(language)
    if not pattern:
        return None
    for line in lines:
        match = pattern.match(line)
        if match:
            return match.group(1)
    return None


def _symbol_spans(lines: list[str], language: str) -> list[tuple[str, int, int]]:
    """Return (symbol, start_line, end_line) 1-indexed, covering the whole file."""
    pattern = _SYMBOL_PATTERNS.get(language)
    if not pattern:
        return []

    starts: list[tuple[str, int]] = []
    for idx, line in enumerate(lines, start=1):
        match = pattern.match(line)
        if match:
            starts.append((match.group(1), idx))
    if not starts:
        return []

    # Everything before the first symbol (package, imports) joins the first span.
    spans: list[tuple[str, int, int]] = []
    for position, (name, start) in enumerate(starts):
        begin = 1 if position == 0 else start
        end = starts[position + 1][1] - 1 if position + 1 < len(starts) else len(lines)
        if end >= begin:
            spans.append((name, begin, end))
    return spans


def _window_chunks(
    lines: list[str],
    language: str,
    symbol: str | None,
    offset: int = 0,
    until: int | None = None,
) -> list[ParsedChunk]:
    end_index = until if until is not None else len(lines)
    chunks: list[ParsedChunk] = []
    cursor = offset
    step = WINDOW_LINES - WINDOW_OVERLAP
    while cursor < end_index:
        stop = min(cursor + WINDOW_LINES, end_index)
        body = "\n".join(lines[cursor:stop])
        if body.strip():
            chunks.append(_chunk(body, cursor + 1, stop, language, symbol))
        if stop >= end_index:
            break
        cursor += step
    return chunks


def _chunk(text: str, start: int, end: int, language: str, symbol: str | None) -> ParsedChunk:
    return ParsedChunk(
        text=text,
        source_kind="code",
        start_line=start,
        end_line=end,
        language=language,
        symbol_name=symbol,
    )
