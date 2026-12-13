from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import get_state
from app.security import UploadRejected
from app.state import AppState

router = APIRouter(prefix="/api/documents", tags=["documents"])

_UPLOAD_READ_CHUNK_BYTES = 64 * 1024


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload incrementally and stop as soon as it exceeds its limit."""
    data = bytearray()
    while True:
        # Read at most one byte beyond the remaining allowance. This bounds
        # memory use to max_bytes + 1, independent of the client file size.
        remaining_with_probe = max_bytes - len(data) + 1
        chunk = await file.read(min(_UPLOAD_READ_CHUNK_BYTES, remaining_with_probe))
        if not chunk:
            return bytes(data)
        if len(data) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.",
            )
        data.extend(chunk)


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
    try:
        data = await _read_upload_limited(file, state.settings.max_upload_bytes)
    finally:
        await file.close()
    target_space = space_id or state.default_space_id

    try:
        result = state.ingest.ingest_bytes(
            target_space, file.filename or "upload", data, file.content_type
        )
    except UploadRejected as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message)

    # A duplicate may arrive while the original document is still queued or
    # indexing. Do not enqueue the same document a second time. Failed
    # documents remain retryable through a duplicate upload.
    should_index = result.created
    if not should_index and result.document["status"] == "failed":
        # Multiple duplicate uploads can observe the same failed snapshot.
        # Claim the failed state atomically so only one request schedules retry.
        should_index = state.store.claim_failed_retry(result.document["id"])
    if should_index:
        background.add_task(state.ingest.index_document, result.document["id"])

    document = state.store.get_document(result.document["id"]) or result.document
    is_indexing = should_index or document["status"] in {"uploaded", "parsing", "indexing"}
    return {
        "document": _public(document),
        "reused_existing_index": result.reused,
        "indexing": is_indexing,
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
    if not state.store.claim_reindex(document_id):
        raise HTTPException(
            status_code=409,
            detail="Document is already queued/indexing or cannot be re-indexed in its current state.",
        )
    background.add_task(state.ingest.index_document, document_id)
    return {"document_id": document_id, "indexing": True}


@router.delete("/{document_id}")
def delete_document(document_id: str, state: AppState = Depends(get_state)) -> dict:
    if not state.ingest.delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True}
