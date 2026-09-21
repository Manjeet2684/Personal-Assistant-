"""Chat orchestration: rewrite -> retrieve -> gate -> prompt -> generate -> cite.

The LLM is the last step, and it is skipped entirely when the evidence gate
fails. Returned sources are always the chunks that were actually placed in the
prompt, never names the model produced on its own.
"""

import logging
import re
import time
from dataclasses import dataclass, field

from app.config import Settings
from app.generate import prompts
from app.generate.citations import hit_to_source
from app.models import ChatRequest, Hit, SourceRef
from app.providers.base import LLMProvider, ProviderError
from app.retrieve.grounding import INSUFFICIENT_EVIDENCE_MESSAGE, evaluate_evidence
from app.retrieve.hybrid import HybridRetriever
from app.store import Store

logger = logging.getLogger(__name__)

HISTORY_TURNS = 4
_CITATION = re.compile(r"\[([0-9a-f]{6})\]")


@dataclass
class ChatResult:
    conversation_id: str
    answer: str
    evidence_status: str
    sources: list[SourceRef] = field(default_factory=list)
    rewritten_query: str | None = None
    timings_ms: dict[str, int] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    gate_reason: str = ""


class ChatService:
    def __init__(
        self,
        store: Store,
        retriever: HybridRetriever,
        llm: LLMProvider,
        settings: Settings,
        cosine_min: float,
    ) -> None:
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.cosine_min = cosine_min

    async def ask(self, request: ChatRequest, request_id: str) -> ChatResult:
        total_started = time.perf_counter()

        conversation_id = request.conversation_id
        if conversation_id and not self.store.conversation_exists(conversation_id):
            conversation_id = None
        if not conversation_id:
            conversation_id = self.store.create_conversation(request.space_id)

        history = self.store.get_messages(conversation_id, limit=HISTORY_TURNS)
        self.store.add_message(conversation_id, "user", request.message, request_id=request_id)

        rewrite_started = time.perf_counter()
        search_query, rewritten = await self._resolve_query(request.message, history)
        rewrite_ms = int((time.perf_counter() - rewrite_started) * 1000)

        retrieve_started = time.perf_counter()
        outcome = self.retriever.search(
            search_query,
            space_id=request.space_id,
            document_ids=request.document_ids,
            k=self.settings.retrieval_k,
            max_per_document=self.settings.max_chunks_per_document,
        )
        retrieve_ms = int((time.perf_counter() - retrieve_started) * 1000)

        decision = evaluate_evidence(outcome, cosine_min=self.cosine_min)
        logger.info(
            "retrieval hits=%d max_cos=%.3f coverage=%.2f fts=%d strong=%d gate=%s/%s in %d ms",
            len(outcome.hits),
            outcome.max_cosine,
            outcome.max_coverage,
            outcome.fts_hits,
            outcome.strong_keyword_hits,
            decision.sufficient,
            decision.reason,
            retrieve_ms,
        )

        if not decision.sufficient:
            # No LLM call at all: the refusal is a property of retrieval.
            result = ChatResult(
                conversation_id=conversation_id,
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                evidence_status="insufficient",
                sources=[],
                rewritten_query=rewritten,
                gate_reason=decision.reason,
                timings_ms={
                    "rewrite": rewrite_ms,
                    "retrieve": retrieve_ms,
                    "llm": 0,
                    "total": int((time.perf_counter() - total_started) * 1000),
                },
            )
            self._persist(conversation_id, result, request_id)
            return result

        evidence = prompts.select_evidence(outcome.hits)
        system = prompts.SYSTEM_PROMPT
        user = prompts.build_user_prompt(request.message, evidence, history)

        llm_started = time.perf_counter()
        try:
            completion = await self.llm.complete(system=system, user=user)
        except ProviderError:
            raise
        llm_ms = int((time.perf_counter() - llm_started) * 1000)

        result = ChatResult(
            conversation_id=conversation_id,
            answer=completion.text,
            evidence_status="grounded",
            sources=self._sources_for(completion.text, evidence),
            rewritten_query=rewritten,
            gate_reason=decision.reason,
            timings_ms={
                "rewrite": rewrite_ms,
                "retrieve": retrieve_ms,
                "llm": llm_ms,
                "total": int((time.perf_counter() - total_started) * 1000),
            },
            usage={
                "input_tokens": completion.input_tokens,
                "output_tokens": completion.output_tokens,
            },
        )
        self._persist(conversation_id, result, request_id)
        return result

    # --- helpers ----------------------------------------------------------

    async def _resolve_query(self, message: str, history: list[dict]) -> tuple[str, str | None]:
        """Make a follow-up question standalone so retrieval has the referent."""
        if not history:
            return message, None

        previous_user = [m["content"] for m in history if m["role"] == "user"]
        fallback = f"{previous_user[-1]} {message}".strip() if previous_user else message

        if not self.settings.enable_query_rewrite:
            return fallback, None

        try:
            completion = await self.llm.complete(
                system=prompts.REWRITE_SYSTEM_PROMPT,
                user=prompts.build_rewrite_prompt(message, history),
            )
        except ProviderError as exc:
            logger.info("query rewrite unavailable (%s); using concatenation", exc)
            return fallback, None

        rewritten = " ".join(completion.text.split())[:300]
        if not rewritten:
            return fallback, None
        return rewritten, rewritten

    def _sources_for(self, answer: str, evidence: list[Hit]) -> list[SourceRef]:
        """Cited-first ordering, but always drawn from what was actually retrieved."""
        by_short_id = {prompts.source_id(hit.chunk_id): hit for hit in evidence}
        cited = [by_short_id[i] for i in dict.fromkeys(_CITATION.findall(answer)) if i in by_short_id]
        chosen = cited or evidence
        return [hit_to_source(hit) for hit in chosen]

    def _persist(self, conversation_id: str, result: ChatResult, request_id: str) -> None:
        self.store.add_message(
            conversation_id,
            "assistant",
            result.answer,
            rewritten_query=result.rewritten_query,
            sources=[s.to_dict() for s in result.sources],
            evidence_status=result.evidence_status,
            request_id=request_id,
        )
