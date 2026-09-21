from fastapi import HTTPException, Request

from app.state import AppState


def get_state(request: Request) -> AppState:
    state: AppState | None = getattr(request.app.state, "pa", None)
    if state is None:  # pragma: no cover - only if startup failed
        raise HTTPException(status_code=503, detail="Application is not ready.")
    return state
