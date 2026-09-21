from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import get_state
from app.security import UploadRejected
from app.state import AppState

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _public(document: dict) -> dict:
    fields = (
        "id",
        "space_id",
        "original_name",
        "ext",
        "mime",
        "size_bytes",
        "sha256",
        "status",
        "error",
        "page_count",
        "chunk_count",
        "created_at",
        "updated_at",
        "indexed_at",
    )
    # stored_path is deliberately not exposed to the browser.
    return {key: document.get(key) for key in fields}


@router.post("", status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    space_id: str | None = Form(default=None),
    state: AppState = Depends(get_state),
) -> dict:
    data = await file.read()
    target_space = space_id or state.default_space_id

    try:
        result = state.ingest.ingest_bytes(
            target_space, file.filename or "upload", data, file.content_type
        )
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)

    if not result.reused:
        background.add_task(state.ingest.index_document, result.document["id"])

    document = state.store.get_document(result.document["id"]) or result.document
    return {
        "document": _public(document),
        "reused_existing_index": result.reused,
        "indexing": not result.reused,
    }


@router.get("")
def list_documents(
    space_id: str | None = None,
    status: str | None = None,
    state: AppState = Depends(get_state),
) -> dict:
    documents = state.store.list_documents(space_id=space_id, status=status)
    return {"documents": [_public(d) for d in documents]}


@router.get("/{document_id}")
def get_document(document_id: str, state: AppState = Depends(get_state)) -> dict:
    document = state.store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _public(document)


@router.post("/{document_id}/reindex", status_code=202)
def reindex_document(
    document_id: str, background: BackgroundTasks, state: AppState = Depends(get_state)
) -> dict:
    document = state.store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    state.store.set_status(document_id, "uploaded", chunk_count=0)
    background.add_task(state.ingest.index_document, document_id)
    return {"document_id": document_id, "indexing": True}


@router.delete("/{document_id}")
def delete_document(document_id: str, state: AppState = Depends(get_state)) -> dict:
    if not state.ingest.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True}
