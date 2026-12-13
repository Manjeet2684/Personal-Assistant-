"""Ingestion: validate -> store -> parse -> chunk -> embed -> index.

Indexing runs in-process on a background task. The SHA-256 gate means re-adding
an unchanged file is free: no parsing, no embedding, no new rows.
"""

import logging
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.ingest import parsers
from app.ingest.hashing import sha256_bytes
from app.providers.base import EmbeddingProvider, ProviderError
from app.security import UploadRejected, document_dir, guess_mime, validate_upload
from app.store import Store, new_id

logger = logging.getLogger(__name__)

EMBED_BATCH = 32


@dataclass
class IngestResult:
    document: dict
    created: bool
    reused: bool


class IngestService:
    def __init__(self, store: Store, settings: Settings, embedder: EmbeddingProvider) -> None:
        self.store = store
        self.settings = settings
        self.embedder = embedder

    # --- intake ----------------------------------------------------------

    def ingest_bytes(
        self, space_id: str, filename: str, data: bytes, content_type: str | None = None
    ) -> IngestResult:
        """Validate and register a file. Returns immediately; indexing is separate."""
        safe_name = validate_upload(
            filename, len(data), self.settings.max_upload_bytes, content_type
        )
        if not self.store.get_space(space_id):
            raise UploadRejected("Unknown knowledge space.", 404)

        digest = sha256_bytes(data)
        existing = self.store.find_document_by_hash(space_id, digest)
        if existing:
            return self._existing_result(existing)

        document_id = new_id()
        target_dir = document_dir(self.settings.files_dir, document_id)
        stored_path = target_dir / safe_name

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            stored_path.write_bytes(data)
            document = self.store.create_document(
                document_id=document_id,
                space_id=space_id,
                original_name=safe_name,
                stored_path=str(stored_path),
                ext=Path(safe_name).suffix.lower(),
                mime=content_type or guess_mime(safe_name),
                size_bytes=len(data),
                sha256=digest,
            )
        except sqlite3.IntegrityError:
            # Another request may have registered the same content after our
            # initial hash lookup. Remove this request's file and reuse the
            # winning row rather than surfacing a duplicate-upload 500.
            self._remove_files(document_id)
            existing = self.store.find_document_by_hash(space_id, digest)
            if existing:
                return self._existing_result(existing)
            raise
        except Exception:
            # A failed database write must not leave an untracked file behind.
            self._remove_files(document_id)
            raise

        return IngestResult(document=document, created=True, reused=False)

    @staticmethod
    def _existing_result(existing: dict) -> IngestResult:
        ready = existing["status"] == "ready"
        if ready:
            logger.info("skipping re-index of unchanged document %s", existing["id"])
        return IngestResult(document=existing, created=False, reused=ready)

    # --- indexing ---------------------------------------------------------

    def index_document(self, document_id: str) -> None:
        document = self.store.get_document(document_id)
        if not document:
            logger.warning("index requested for unknown document %s", document_id)
            return

        started = time.perf_counter()
        path = Path(document["stored_path"])
        try:
            self.store.set_status(document_id, "parsing")
            if not path.exists():
                raise parsers.ParseError("Stored file is missing from disk.")

            parsed = parsers.parse(path, document["ext"], document["original_name"])
            chunks = [c for c in parsed.chunks if c.text.strip()]
            if not chunks:
                raise parsers.ParseError("No indexable text was extracted from this file.")

            self.store.set_status(document_id, "indexing", page_count=parsed.page_count)

            vectors = self._embed_chunks([c.text for c in chunks])
            self.store.write_chunks(
                document_id,
                document["original_name"],
                chunks,
                vectors,
                self.embedder.model_name,
            )
            self.store.set_status(
                document_id,
                "ready",
                page_count=parsed.page_count,
                chunk_count=len(chunks),
            )
            logger.info(
                "indexed %s (%d chunks) in %d ms",
                document["original_name"],
                len(chunks),
                int((time.perf_counter() - started) * 1000),
            )
        except (parsers.ParseError, ProviderError) as exc:
            self._fail(document_id, str(exc))
        except Exception as exc:  # noqa: BLE001 - never leave a document mid-status
            logger.exception("unexpected indexing failure for %s", document_id)
            self._fail(document_id, f"{type(exc).__name__}: {exc}")

    def _embed_chunks(self, texts: list[str]):
        import numpy as np

        batches = []
        for start in range(0, len(texts), EMBED_BATCH):
            batches.append(self.embedder.embed_texts(texts[start : start + EMBED_BATCH]))
        return np.vstack(batches) if batches else np.zeros((0, self.embedder.dim))

    def _fail(self, document_id: str, message: str) -> None:
        logger.warning("indexing failed for %s: %s", document_id, message)
        self.store.clear_index(document_id)
        self.store.set_status(document_id, "failed", error=message[:500], chunk_count=0)

    # --- deletion ----------------------------------------------------------

    def delete_document(self, document_id: str) -> bool:
        document = self.store.get_document(document_id)
        if not document:
            return False
        deleted = self.store.delete_document(document_id)
        if deleted:
            self._remove_files(document_id)
        return deleted

    def delete_space_files(self, document_ids: list[str]) -> None:
        for document_id in document_ids:
            self._remove_files(document_id)

    def _remove_files(self, document_id: str) -> None:
        try:
            shutil.rmtree(document_dir(self.settings.files_dir, document_id), ignore_errors=True)
        except ValueError:
            logger.warning("refusing to remove files for malformed id %s", document_id)
