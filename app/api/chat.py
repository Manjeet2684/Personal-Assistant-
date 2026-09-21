from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import get_state
from app.logging import get_request_id
from app.models import ChatRequest
from app.providers.base import ProviderError
from app.state import AppState

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
async def chat(payload: ChatRequest, state: AppState = Depends(get_state)) -> dict:
    request_id = get_request_id()
    try:
        result = await state.chat.ask(payload, request_id)
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    return {
        "request_id": request_id,
        "conversation_id": result.conversation_id,
        "evidence_status": result.evidence_status,
        "rewritten_query": result.rewritten_query,
        "answer": result.answer,
        "sources": [s.to_dict() for s in result.sources],
        "timings_ms": result.timings_ms,
        "usage": result.usage,
    }


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str, state: AppState = Depends(get_state)) -> dict:
    if not state.store.conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        "conversation_id": conversation_id,
        "messages": state.store.get_messages(conversation_id),
    }
