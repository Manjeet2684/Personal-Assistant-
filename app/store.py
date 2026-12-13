"""SQLite data access.

One connection guarded by a lock. Chunk text, the FTS5 index and the embedding
blobs are written in a single transaction so the three views of a document can
never drift apart.
"""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.db import connect, init_schema
from app.models import ParsedChunk


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


class Store:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.conn = connect(db_path)
        self._lock = threading.RLock()
        init_schema(self.conn)

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # --- spaces ----------------------------------------------------------

    def ensure_default_space(self, name: str = "General") -> str:
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM knowledge_spaces ORDER BY created_at LIMIT 1"
            ).fetchone()
            if row:
                return row["id"]
        return self.create_space(name)

    def create_space(self, name: str) -> str:
        space_id = new_id()
        with self._lock:
            self.conn.execute(
                "INSERT INTO knowledge_spaces (id, name, created_at) VALUES (?, ?, ?)",
                (space_id, name.strip(), now_iso()),
            )
            self.conn.commit()
        return space_id

    def list_spaces(self) -> list[dict]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT s.id, s.name, s.created_at,
                       (SELECT COUNT(*) FROM documents d WHERE d.space_id = s.id) AS document_count
                FROM knowledge_spaces s ORDER BY s.created_at
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_space(self, space_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, name, created_at FROM knowledge_spaces WHERE id = ?", (space_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_space_by_name(self, name: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, name, created_at FROM knowledge_spaces WHERE name = ?", (name,)
            ).fetchone()
        return dict(row) if row else None

    def rename_space(self, space_id: str, name: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE knowledge_spaces SET name = ? WHERE id = ?", (name.strip(), space_id)
            )
            self.conn.commit()

    def delete_space(self, space_id: str) -> list[str]:
        """Delete a space and return the ids of the documents it contained."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id FROM documents WHERE space_id = ?", (space_id,)
            ).fetchall()
            document_ids = [r["id"] for r in rows]
            for document_id in document_ids:
                self._clear_index(document_id)
            self.conn.execute("DELETE FROM knowledge_spaces WHERE id = ?", (space_id,))
            self.conn.commit()
        return document_ids

    # --- documents -------------------------------------------------------

    def find_document_by_hash(self, space_id: str, sha256: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE space_id = ? AND sha256 = ?", (space_id, sha256)
            ).fetchone()
        return dict(row) if row else None

    def create_document(
        self,
        *,
        document_id: str,
        space_id: str,
        original_name: str,
        stored_path: str,
        ext: str,
        mime: str,
        size_bytes: int,
        sha256: str,
    ) -> dict:
        timestamp = now_iso()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO documents (id, space_id, original_name, stored_path, ext, mime,
                                       size_bytes, sha256, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?)
                """,
                (
                    document_id,
                    space_id,
                    original_name,
                    stored_path,
                    ext,
                    mime,
                    size_bytes,
                    sha256,
                    timestamp,
                    timestamp,
                ),
            )
            self.conn.commit()
        return self.get_document(document_id)  # type: ignore[return-value]

    def get_document(self, document_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self, space_id: str | None = None, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM documents"
        clauses, params = [], []
        if space_id:
            clauses.append("space_id = ?")
            params.append(space_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def claim_reindex(self, document_id: str) -> bool:
        """Atomically move a completed/failed document back to queued state.

        A conditional update prevents concurrent reindex requests from queuing
        multiple indexing tasks for the same document.
        """
        with self._lock:
            cursor = self.conn.execute(
                """
                UPDATE documents
                SET status = 'uploaded', error = NULL, chunk_count = 0, updated_at = ?
                WHERE id = ? AND status IN ('ready', 'failed')
                """,
                (now_iso(), document_id),
            )
            self.conn.commit()
            return cursor.rowcount == 1

    def claim_failed_retry(self, document_id: str) -> bool:
        """Atomically claim a failed document for a duplicate-upload retry.

        Unlike claim_reindex, this only transitions failed documents. Concurrent
        duplicate uploads therefore cannot enqueue more than one retry.
        """
        with self._lock:
            cursor = self.conn.execute(
                """
                UPDATE documents
                SET status = 'uploaded', error = NULL, chunk_count = 0, updated_at = ?
                WHERE id = ? AND status = 'failed'
                """,
                (now_iso(), document_id),
            )
            self.conn.commit()
            return cursor.rowcount == 1

    def set_status(
        self,
        document_id: str,
        status: str,
        *,
        error: str | None = None,
        page_count: int | None = None,
        chunk_count: int | None = None,
    ) -> None:
        fields = ["status = ?", "updated_at = ?"]
        params: list = [status, now_iso()]
        fields.append("error = ?")
        params.append(error)
        if page_count is not None:
            fields.append("page_count = ?")
            params.append(page_count)
        if chunk_count is not None:
            fields.append("chunk_count = ?")
            params.append(chunk_count)
        if status == "ready":
            fields.append("indexed_at = ?")
            params.append(now_iso())
        params.append(document_id)
        with self._lock:
            self.conn.execute(f"UPDATE documents SET {', '.join(fields)} WHERE id = ?", params)
            self.conn.commit()

    def update_hash(self, document_id: str, sha256: str, size_bytes: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE documents SET sha256 = ?, size_bytes = ?, updated_at = ? WHERE id = ?",
                (sha256, size_bytes, now_iso(), document_id),
            )
            self.conn.commit()

    def delete_document(self, document_id: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT id FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if not row:
                return False
            self._clear_index(document_id)
            self.conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self.conn.commit()
        return True

    def mark_interrupted(self) -> int:
        """Indexing runs in-process, so anything still 'parsing'/'indexing' at
        startup died with the previous process."""
        with self._lock:
            cursor = self.conn.execute(
                """
                UPDATE documents SET status = 'failed', error = ?, updated_at = ?
                WHERE status IN ('uploaded', 'parsing', 'indexing')
                """,
                ("Indexing was interrupted before completion. Re-index to retry.", now_iso()),
            )
            self.conn.commit()
            return cursor.rowcount

    # --- chunks / index --------------------------------------------------

    def _clear_index(self, document_id: str) -> None:
        self.conn.execute(
            "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
            (document_id,),
        )
        self.conn.execute(
            "DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
            (document_id,),
        )
        self.conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))

    def clear_index(self, document_id: str) -> None:
        with self._lock:
            self._clear_index(document_id)
            self.conn.commit()

    def write_chunks(
        self,
        document_id: str,
        original_name: str,
        chunks: list[ParsedChunk],
        vectors: np.ndarray,
        model: str,
    ) -> list[str]:
        if len(chunks) != len(vectors):
            raise ValueError("chunk/vector count mismatch")
        dim = int(vectors.shape[1]) if len(vectors) else 0
        chunk_ids: list[str] = []
        with self._lock:
            self._clear_index(document_id)
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                chunk_id = new_id()
                chunk_ids.append(chunk_id)
                self.conn.execute(
                    """
                    INSERT INTO chunks (id, document_id, chunk_index, text, heading_path,
                                        page_start, page_end, start_line, end_line, symbol_name,
                                        language, source_kind, token_est)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        document_id,
                        index,
                        chunk.text,
                        chunk.heading_path,
                        chunk.page_start,
                        chunk.page_end,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.symbol_name,
                        chunk.language,
                        chunk.source_kind,
                        max(len(chunk.text) // 4, 1),
                    ),
                )
                self.conn.execute(
                    """
                    INSERT INTO chunks_fts (chunk_id, text, original_name, symbol_name, heading_path)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        chunk_id,
                        chunk.text,
                        original_name,
                        chunk.symbol_name or "",
                        chunk.heading_path or "",
                    ),
                )
                self.conn.execute(
                    "INSERT INTO embeddings (chunk_id, model, dim, vector) VALUES (?, ?, ?, ?)",
                    (
                        chunk_id,
                        model,
                        dim,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    ),
                )
            self.conn.commit()
        return chunk_ids

    def count_chunks(self, document_id: str | None = None) -> int:
        with self._lock:
            if document_id:
                row = self.conn.execute(
                    "SELECT COUNT(*) AS c FROM chunks WHERE document_id = ?", (document_id,)
                ).fetchone()
            else:
                row = self.conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()
        return int(row["c"])

    def get_chunk(self, chunk_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                """
                SELECT c.*, d.original_name, d.space_id
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
        return dict(row) if row else None

    def candidate_filter_sql(
        self, space_id: str | None, document_ids: list[str] | None
    ) -> tuple[str, list]:
        clauses = ["d.status = 'ready'"]
        params: list = []
        if space_id:
            clauses.append("d.space_id = ?")
            params.append(space_id)
        if document_ids:
            placeholders = ",".join("?" for _ in document_ids)
            clauses.append(f"d.id IN ({placeholders})")
            params.extend(document_ids)
        return " AND ".join(clauses), params

    def load_vectors(
        self, space_id: str | None = None, document_ids: list[str] | None = None
    ) -> tuple[list[dict], np.ndarray]:
        """Load candidate chunk metadata plus a matrix of their embeddings."""
        where, params = self.candidate_filter_sql(space_id, document_ids)
        with self._lock:
            rows = self.conn.execute(
                f"""
                SELECT c.id AS chunk_id, c.document_id, c.text, c.heading_path, c.page_start,
                       c.page_end, c.start_line, c.end_line, c.symbol_name, c.language,
                       c.source_kind, d.original_name, d.space_id, e.vector, e.dim
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN embeddings e ON e.chunk_id = c.id
                WHERE {where}
                """,
                params,
            ).fetchall()

        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)

        dim = int(rows[0]["dim"])
        usable = [r for r in rows if int(r["dim"]) == dim]
        matrix = np.frombuffer(b"".join(bytes(r["vector"]) for r in usable), dtype=np.float32)
        matrix = matrix.reshape(len(usable), dim)
        metadata = [{k: r[k] for k in r.keys() if k != "vector"} for r in usable]
        return metadata, matrix

    def fts_search(
        self,
        match_query: str,
        space_id: str | None,
        document_ids: list[str] | None,
        limit: int,
    ) -> list[dict]:
        where, params = self.candidate_filter_sql(space_id, document_ids)
        sql = f"""
            SELECT c.id AS chunk_id, c.document_id, c.text, c.heading_path, c.page_start,
                   c.page_end, c.start_line, c.end_line, c.symbol_name, c.language,
                   c.source_kind, d.original_name, d.space_id, bm25(chunks_fts) AS bm25_score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE chunks_fts MATCH ? AND {where}
            ORDER BY bm25_score
            LIMIT ?
        """
        with self._lock:
            rows = self.conn.execute(sql, [match_query, *params, limit]).fetchall()
        return [dict(r) for r in rows]

    def literal_search(
        self,
        needle: str,
        space_id: str | None,
        document_ids: list[str] | None,
        limit: int,
    ) -> list[dict]:
        """Substring fallback for identifiers the FTS tokenizer splits apart."""
        where, params = self.candidate_filter_sql(space_id, document_ids)
        pattern = f"%{needle}%"
        sql = f"""
            SELECT c.id AS chunk_id, c.document_id, c.text, c.heading_path, c.page_start,
                   c.page_end, c.start_line, c.end_line, c.symbol_name, c.language,
                   c.source_kind, d.original_name, d.space_id
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {where} AND (c.text LIKE ? OR d.original_name LIKE ? OR c.symbol_name LIKE ?)
            LIMIT ?
        """
        with self._lock:
            rows = self.conn.execute(sql, [*params, pattern, pattern, pattern, limit]).fetchall()
        return [dict(r) for r in rows]

    def embedding_models(self) -> list[str]:
        with self._lock:
            rows = self.conn.execute("SELECT DISTINCT model FROM embeddings").fetchall()
        return [r["model"] for r in rows]

    # --- conversations ---------------------------------------------------

    def create_conversation(self, space_id: str | None) -> str:
        conversation_id = new_id()
        with self._lock:
            self.conn.execute(
                "INSERT INTO conversations (id, space_id, created_at) VALUES (?, ?, ?)",
                (conversation_id, space_id, now_iso()),
            )
            self.conn.commit()
        return conversation_id

    def conversation_exists(self, conversation_id: str) -> bool:
        with self._lock:
            row = self.conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return row is not None

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        *,
        rewritten_query: str | None = None,
        sources: list[dict] | None = None,
        evidence_status: str | None = None,
        request_id: str | None = None,
    ) -> str:
        message_id = new_id()
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, rewritten_query,
                                      sources_json, evidence_status, request_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    rewritten_query,
                    json.dumps(sources) if sources is not None else None,
                    evidence_status,
                    request_id,
                    now_iso(),
                ),
            )
            self.conn.commit()
        return message_id

    def get_messages(self, conversation_id: str, limit: int | None = None) -> list[dict]:
        sql = "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid"
        with self._lock:
            rows = self.conn.execute(sql, (conversation_id,)).fetchall()
        messages = [dict(r) for r in rows]
        for message in messages:
            message["sources"] = json.loads(message["sources_json"]) if message["sources_json"] else []
            message.pop("sources_json", None)
        return messages[-limit:] if limit else messages

    def stats(self) -> dict:
        with self._lock:
            spaces = self.conn.execute("SELECT COUNT(*) AS c FROM knowledge_spaces").fetchone()["c"]
            documents = self.conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
            ready = self.conn.execute(
                "SELECT COUNT(*) AS c FROM documents WHERE status='ready'"
            ).fetchone()["c"]
            chunks = self.conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
        return {
            "spaces": spaces,
            "documents": documents,
            "ready_documents": ready,
            "chunks": chunks,
        }
