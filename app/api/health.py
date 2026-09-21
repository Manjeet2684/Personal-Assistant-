from fastapi import APIRouter, Depends

from app.api.deps import get_state
from app.state import AppState

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/ready")
def ready(state: AppState = Depends(get_state)) -> dict:
    try:
        stats = state.store.stats()
        database_ok = True
    except Exception:  # noqa: BLE001
        stats, database_ok = {}, False

    return {
        "status": "ready" if database_ok else "degraded",
        "database": database_ok,
        "embedding_model": state.embedder.model_name,
        "embedding_model_loaded": state.embedder_ready(),
        "llm_provider": getattr(state.llm, "name", "unknown"),
        "llm_configured": bool(getattr(state.llm, "configured", True)),
        "cosine_min": state.cosine_min,
        "stats": stats,
    }
