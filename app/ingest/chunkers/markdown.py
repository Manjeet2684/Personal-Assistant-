"""Markdown chunking.

Sections are cut on ATX headings so every chunk carries a heading path such as
"Architecture > Circuit Breaker". Fenced code blocks are never split by the
heading pass, and oversized sections fall back to prose splitting that skips
over fences.
"""

import re

from app.ingest.chunkers.prose import TARGET_CHARS, split_prose
from app.models import ParsedChunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def chunk_markdown(text: str) -> list[ParsedChunk]:
    sections = _split_sections(text)
    chunks: list[ParsedChunk] = []
    for heading_path, body in sections:
        body = body.strip()
        if not body:
            continue
        for piece in _split_section_body(body):
            chunks.append(
                ParsedChunk(
                    text=_with_heading(heading_path, piece),
                    source_kind="markdown",
                    heading_path=heading_path or None,
                )
            )
    return chunks


def _with_heading(heading_path: str, body: str) -> str:
    """Repeat the heading inside the chunk text so retrieval sees the context."""
    if not heading_path:
        return body
    if body.lstrip().startswith("#"):
        return body
    return f"{heading_path}\n\n{body}"


def _split_sections(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_path = ""
    current: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in lines:
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
            current.append(line)
            continue

        heading = None if in_fence else _HEADING.match(line)
        if heading:
            if current:
                sections.append((current_path, current))
                current = []
            level, title = len(heading.group(1)), heading.group(2)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            current_path = " > ".join(t for _, t in stack)
            current = [line]
        else:
            current.append(line)

    if current:
        sections.append((current_path, current))
    return [(path, "\n".join(body)) for path, body in sections]


def _split_section_body(body: str) -> list[str]:
    if len(body) <= TARGET_CHARS:
        return [body]

    blocks = _split_out_fences(body)
    pieces: list[str] = []
    for is_code, block in blocks:
        if not block.strip():
            continue
        if is_code:
            pieces.extend(_split_code_block(block))
        else:
            pieces.extend(split_prose(block))
    return pieces or [body]


def _split_out_fences(body: str) -> list[tuple[bool, str]]:
    blocks: list[tuple[bool, str]] = []
    buffer: list[str] = []
    in_fence = False
    fence_marker = ""

    for line in body.splitlines():
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                if buffer:
                    blocks.append((False, "\n".join(buffer)))
                    buffer = []
                in_fence, fence_marker = True, marker
                buffer.append(line)
                continue
            if marker == fence_marker:
                buffer.append(line)
                blocks.append((True, "\n".join(buffer)))
                buffer, in_fence = [], False
                continue
        buffer.append(line)

    if buffer:
        blocks.append((in_fence, "\n".join(buffer)))
    return blocks


def _split_code_block(block: str) -> list[str]:
    if len(block) <= TARGET_CHARS * 2:
        return [block]
    lines = block.splitlines()
    fence_line = lines[0] if _FENCE.match(lines[0]) else "```"
    closing = "```"
    pieces: list[str] = []
    window: list[str] = []
    size = 0
    for line in lines[1:]:
        if _FENCE.match(line):
            continue
        window.append(line)
        size += len(line) + 1
        if size >= TARGET_CHARS:
            pieces.append("\n".join([fence_line, *window, closing]))
            window, size = [], 0
    if window:
        pieces.append("\n".join([fence_line, *window, closing]))
    return pieces
