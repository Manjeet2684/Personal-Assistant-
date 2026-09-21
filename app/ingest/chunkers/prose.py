"""Prose chunking.

Splits on paragraph boundaries first and only falls back to hard character
windows when a single paragraph is oversized. Page attribution is never mixed:
callers chunk one page at a time so every chunk keeps an exact page number.
"""

TARGET_CHARS = 850
OVERLAP_CHARS = 120
MIN_CHARS = 40


def split_prose(text: str, target: int = TARGET_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= target:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > target:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(para, target, overlap))
            continue
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= target:
            current = candidate
        else:
            chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    return _merge_slivers(chunks, target)


def _hard_split(text: str, target: int, overlap: int) -> list[str]:
    step = max(target - overlap, 1)
    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + target, len(text))
        if end < len(text):
            window = text.rfind(" ", start + step // 2, end)
            if window != -1:
                end = window
        part = text[start:end].strip()
        if part:
            parts.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return parts


def _merge_slivers(chunks: list[str], target: int) -> list[str]:
    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < MIN_CHARS and len(merged[-1]) + len(chunk) <= target * 1.2:
            merged[-1] = f"{merged[-1]}\n\n{chunk}"
        else:
            merged.append(chunk)
    return merged
