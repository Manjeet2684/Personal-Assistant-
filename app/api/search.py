import time

from fastapi import APIRouter, Depends

from app.api.deps import get_state
from app.generate.citations import build_locator, make_snippet
from app.logging import get_request_id
from app.models import SearchRequest
from app.state import AppState

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("")
def search(payload: SearchRequest, state: AppState = Depends(get_state)) -> dict:
    """Ranked retrieval with no LLM involved. Works without an API key."""
    started = time.perf_counter()
    outcome = state.retriever.search(
        payload.q,
        space_id=payload.space_id,
        document_ids=payload.document_ids,
        k=payload.k,
    )
    elapsed = int((time.perf_counter() - started) * 1000)

    results = [
        {
            "chunk_id": hit.chunk_id,
            "document_id": hit.document_id,
            "space_id": hit.space_id,
            "filename": hit.filename,
            "locator": build_locator(hit),
            "snippet": make_snippet(hit.text, 320),
            "score": round(hit.score, 6),
            "cosine": round(hit.cosine, 4) if hit.cosine is not None else None,
            "coverage": round(hit.coverage, 3),
            "source_kind": hit.source_kind,
            "language": hit.language,
            "page_start": hit.page_start,
            "start_line": hit.start_line,
            "end_line": hit.end_line,
            "symbol_name": hit.symbol_name,
        }
        for hit in outcome.hits
    ]
    return {
        "request_id": get_request_id(),
        "query": payload.q,
        "results": results,
        "took_ms": elapsed,
        "max_cosine": round(outcome.max_cosine, 4),
    }
