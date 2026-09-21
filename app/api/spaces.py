import sqlite3

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_state
from app.models import SpaceCreate, SpaceRename
from app.state import AppState

router = APIRouter(prefix="/api/spaces", tags=["spaces"])


@router.get("")
def list_spaces(state: AppState = Depends(get_state)) -> dict:
    return {"spaces": state.store.list_spaces(), "default_space_id": state.default_space_id}


@router.post("", status_code=201)
def create_space(payload: SpaceCreate, state: AppState = Depends(get_state)) -> dict:
    name = payload.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Space name cannot be empty.")
    existing = state.store.get_space_by_name(name)
    if existing:
        raise HTTPException(status_code=409, detail="A space with that name already exists.")
    try:
        space_id = state.store.create_space(name)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="A space with that name already exists.")
    return state.store.get_space(space_id)  # type: ignore[return-value]


@router.patch("/{space_id}")
def rename_space(
    space_id: str, payload: SpaceRename, state: AppState = Depends(get_state)
) -> dict:
    if not state.store.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found.")
    try:
        state.store.rename_space(space_id, payload.name)
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="A space with that name already exists.")
    return state.store.get_space(space_id)  # type: ignore[return-value]


@router.delete("/{space_id}")
def delete_space(space_id: str, state: AppState = Depends(get_state)) -> dict:
    if not state.store.get_space(space_id):
        raise HTTPException(status_code=404, detail="Space not found.")
    if space_id == state.default_space_id:
        raise HTTPException(status_code=400, detail="The default space cannot be deleted.")
    document_ids = state.store.delete_space(space_id)
    state.ingest.delete_space_files(document_ids)
    return {"deleted": True, "documents_removed": len(document_ids)}
