"""Hybrid retrieval: BM25 (FTS5) + cosine (numpy) merged with Reciprocal Rank Fusion.

Vector-only search loses on the queries a developer actually types -
`RedisRateLimiter`, `application.yml`, `HTTP 504`. Keyword-only search loses on
paraphrase. Fusing the two ranked lists costs one extra SQL query and keeps both.
"""

import logging
import re

import numpy as np

from app.models import Hit, RetrievalOutcome
from app.providers.base import EmbeddingProvider
from app.retrieve.lexical import content_terms, term_coverage
from app.store import Store

logger = logging.getLogger(__name__)

RRF_K = 60
CANDIDATE_MULTIPLIER = 5
MIN_CANDIDATES = 30

_TOKEN = re.compile(r"[A-Za-z0-9_.]+")
# Identifier-ish: CamelCase, snake_case, dotted names, file names, CONSTANT_CASE.
_IDENTIFIER = re.compile(r"^(?=.*[A-Za-z])(?:\w*[._]\w+|[a-z]+[A-Z]\w*|[A-Z][a-zA-Z0-9]*[A-Z]\w*|[A-Z0-9_]{3,})$")


def build_match_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression.

    User input is never passed through raw: FTS5 operators would otherwise cause
    syntax errors or surprising boolean semantics.
    """
    tokens = _TOKEN.findall(query)
    terms: list[str] = []
    for token in tokens:
        token = token.strip(".")
        if len(token) < 2:
            continue
        terms.append('"' + token.replace('"', "") + '"')
        # Dotted names are split by the tokenizer; index the parts too.
        if "." in token:
            terms.extend(
                '"' + part + '"' for part in token.split(".") if len(part) >= 2
            )
    if not terms:
        return ""
    unique = list(dict.fromkeys(terms))[:24]
    return " OR ".join(unique)


def extract_identifiers(query: str) -> list[str]:
    found = []
    for token in _TOKEN.findall(query):
        token = token.strip(".")
        if len(token) >= 3 and _IDENTIFIER.match(token):
            found.append(token)
    return list(dict.fromkeys(found))[:5]


def _row_to_hit(row: dict, score: float) -> Hit:
    return Hit(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        space_id=row["space_id"],
        filename=row["original_name"],
        text=row["text"],
        score=score,
        source_kind=row.get("source_kind") or "prose",
        heading_path=row.get("heading_path"),
        page_start=row.get("page_start"),
        page_end=row.get("page_end"),
        start_line=row.get("start_line"),
        end_line=row.get("end_line"),
        symbol_name=row.get("symbol_name"),
        language=row.get("language"),
    )


class HybridRetriever:
    def __init__(self, store: Store, embedder: EmbeddingProvider, cosine_min: float = 0.3) -> None:
        self.store = store
        self.embedder = embedder
        self.cosine_min = cosine_min

    def search(
        self,
        query: str,
        *,
        space_id: str | None = None,
        document_ids: list[str] | None = None,
        k: int = 8,
        max_per_document: int | None = None,
    ) -> RetrievalOutcome:
        query = (query or "").strip()
        if not query:
            return RetrievalOutcome()

        candidate_limit = max(k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES)
        keyword_rows, strong_ids = self._keyword_rows(query, space_id, document_ids, candidate_limit)
        vector_rows, cosines = self._vector_rows(query, space_id, document_ids, candidate_limit)

        fused = self._fuse(keyword_rows, vector_rows)
        if not fused:
            return RetrievalOutcome(hits=[], max_cosine=0.0, fts_hits=len(keyword_rows))

        terms = content_terms(query)
        hits: list[Hit] = []
        for chunk_id, (row, score) in fused.items():
            hit = _row_to_hit(row, score)
            hit.cosine = cosines.get(chunk_id)
            hit.coverage = term_coverage(terms, hit.text)
            # A chunk with no word in common with the question and weak
            # similarity is noise; returning it would make search look broken
            # whenever the corpus is small.
            if hit.coverage == 0.0 and (hit.cosine or 0.0) < self.cosine_min:
                continue
            hits.append(hit)
        hits.sort(key=lambda h: h.score, reverse=True)

        if max_per_document:
            hits = self._cap_per_document(hits, max_per_document)

        top = hits[:k]
        max_cosine = max((c for c in cosines.values()), default=0.0)
        return RetrievalOutcome(
            hits=top,
            max_cosine=float(max_cosine),
            fts_hits=len(keyword_rows),
            strong_keyword_hits=sum(1 for h in top if h.chunk_id in strong_ids),
            max_coverage=max((h.coverage for h in top), default=0.0),
        )

    # --- individual retrievers -------------------------------------------

    def _keyword_rows(
        self, query: str, space_id: str | None, document_ids: list[str] | None, limit: int
    ) -> tuple[list[dict], set[str]]:
        """Return keyword-ranked rows plus the ids backed by an exact identifier match."""
        rows: list[dict] = []
        match_query = build_match_query(query)
        if match_query:
            try:
                rows = self.store.fts_search(match_query, space_id, document_ids, limit)
            except Exception as exc:  # noqa: BLE001 - malformed MATCH must not 500
                logger.warning("fts search failed, falling back to literal: %s", exc)
                rows = []

        # Force exact identifier matches to the front of the keyword list even
        # when BM25 ranks them poorly; this is the code-search path.
        strong_ids: set[str] = set()
        seen = {r["chunk_id"] for r in rows}
        for identifier in extract_identifiers(query):
            for row in self.store.literal_search(identifier, space_id, document_ids, 10):
                strong_ids.add(row["chunk_id"])
                if row["chunk_id"] not in seen:
                    seen.add(row["chunk_id"])
                    rows.insert(0, row)
        return rows[: limit * 2], strong_ids

    def _vector_rows(
        self, query: str, space_id: str | None, document_ids: list[str] | None, limit: int
    ) -> tuple[list[dict], dict[str, float]]:
        metadata, matrix = self.store.load_vectors(space_id, document_ids)
        if not metadata or matrix.size == 0:
            return [], {}

        query_vector = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        if query_vector.shape[0] != matrix.shape[1]:
            logger.warning(
                "embedding dimension mismatch (query=%d index=%d); skipping vector search",
                query_vector.shape[0],
                matrix.shape[1],
            )
            return [], {}

        norm = float(np.linalg.norm(query_vector)) or 1.0
        scores = matrix @ (query_vector / norm)
        count = min(limit, len(scores))
        top_indices = np.argpartition(-scores, count - 1)[:count]
        top_indices = top_indices[np.argsort(-scores[top_indices])]

        rows = [metadata[i] for i in top_indices]
        cosines = {metadata[i]["chunk_id"]: float(scores[i]) for i in top_indices}
        return rows, cosines

    # --- fusion ------------------------------------------------------------

    def _fuse(
        self, keyword_rows: list[dict], vector_rows: list[dict]
    ) -> dict[str, tuple[dict, float]]:
        fused: dict[str, tuple[dict, float]] = {}
        for ranked in (keyword_rows, vector_rows):
            for rank, row in enumerate(ranked):
                chunk_id = row["chunk_id"]
                contribution = 1.0 / (RRF_K + rank + 1)
                if chunk_id in fused:
                    existing_row, existing_score = fused[chunk_id]
                    fused[chunk_id] = (existing_row, existing_score + contribution)
                else:
                    fused[chunk_id] = (row, contribution)
        return fused

    @staticmethod
    def _cap_per_document(hits: list[Hit], max_per_document: int) -> list[Hit]:
        counts: dict[str, int] = {}
        kept: list[Hit] = []
        for hit in hits:
            count = counts.get(hit.document_id, 0)
            if count >= max_per_document:
                continue
            counts[hit.document_id] = count + 1
            kept.append(hit)
        return kept
