from app.models import Hit, SourceRef

SNIPPET_CHARS = 240


def build_locator(hit: Hit) -> str:
    """Human-readable pointer the user can act on: page, heading, or line range."""
    name = hit.filename
    if hit.page_start:
        if hit.page_end and hit.page_end != hit.page_start:
            return f"{name} - p. {hit.page_start}-{hit.page_end}"
        return f"{name} - p. {hit.page_start}"
    if hit.start_line:
        location = (
            f"{name}:{hit.start_line}-{hit.end_line}"
            if hit.end_line and hit.end_line != hit.start_line
            else f"{name}:{hit.start_line}"
        )
        return f"{location} ({hit.symbol_name})" if hit.symbol_name else location
    if hit.heading_path:
        return f"{name} - {hit.heading_path}"
    return name


def make_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "\u2026"


def hit_to_source(hit: Hit) -> SourceRef:
    return SourceRef(
        document_id=hit.document_id,
        chunk_id=hit.chunk_id,
        filename=hit.filename,
        space_id=hit.space_id,
        locator=build_locator(hit),
        snippet=make_snippet(hit.text),
        page_start=hit.page_start,
        page_end=hit.page_end,
        heading_path=hit.heading_path,
        start_line=hit.start_line,
        end_line=hit.end_line,
        symbol_name=hit.symbol_name,
    )
