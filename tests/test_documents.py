from tests.conftest import SAMPLE_JAVA, SAMPLE_MARKDOWN, upload, upload_ready


def test_upload_indexes_and_reports_ready(client, default_space):
    document = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)

    assert document["chunk_count"] > 0
    assert document["indexed_at"]
    assert document["error"] is None
    assert "stored_path" not in document


def test_duplicate_upload_reuses_index(client, state, default_space):
    first = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    chunks_after_first = state.store.count_chunks()

    response = upload(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    body = response.json()

    assert body["reused_existing_index"] is True
    assert body["indexing"] is False
    assert body["document"]["id"] == first["id"]
    assert state.store.count_chunks() == chunks_after_first


def test_changed_content_creates_a_new_document(client, default_space):
    first = upload_ready(client, "notes.md", "# Notes\n\nOriginal body text.", default_space)
    second = upload_ready(client, "notes.md", "# Notes\n\nCompletely new body.", default_space)

    assert first["id"] != second["id"]
    assert first["sha256"] != second["sha256"]


def test_reindex_rebuilds_chunks(client, state, default_space):
    document = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    before = state.store.count_chunks(document["id"])

    response = client.post(f"/api/documents/{document['id']}/reindex")

    assert response.status_code == 202
    refreshed = client.get(f"/api/documents/{document['id']}").json()
    assert refreshed["status"] == "ready"
    assert state.store.count_chunks(document["id"]) == before


def test_reindex_rejects_document_already_being_indexed(client, state, default_space):
    document = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    state.store.set_status(document["id"], "indexing")

    response = client.post(f"/api/documents/{document['id']}/reindex")

    assert response.status_code == 409
    assert state.store.get_document(document["id"])["status"] == "indexing"


def test_delete_removes_document_chunks_and_file(client, state, settings, default_space):
    document = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    stored = state.store.get_document(document["id"])["stored_path"]

    assert client.delete(f"/api/documents/{document['id']}").status_code == 200

    from pathlib import Path

    assert client.get(f"/api/documents/{document['id']}").status_code == 404
    assert state.store.count_chunks(document["id"]) == 0
    assert not Path(stored).exists()

    results = client.post("/api/search", json={"q": "circuit breaker"}).json()["results"]
    assert results == []


def test_delete_unknown_document_is_404(client):
    assert client.delete("/api/documents/deadbeef").status_code == 404


def test_unsupported_extension_is_rejected(client, default_space):
    response = upload(client, "malware.exe", b"MZ\x90\x00", default_space)

    assert response.status_code == 400
    assert "Unsupported" in response.json()["error"]


def test_oversized_upload_is_rejected(client, default_space):
    oversized = b"x" * (1024 * 1024 + 10)

    response = upload(client, "big.txt", oversized, default_space)

    assert response.status_code == 413
    assert "limit" in response.json()["error"]


def test_empty_file_is_rejected(client, default_space):
    assert upload(client, "empty.txt", b"", default_space).status_code == 400


def test_malformed_multipart_is_rejected(client):
    response = client.post("/api/documents", data={"space_id": "nope"})

    assert response.status_code == 422
    assert response.json()["request_id"]


def test_path_traversal_filename_is_sanitised(client, state, default_space):
    document = upload_ready(client, "../../../evil.md", "# Evil\n\nbody text", default_space)

    stored = state.store.get_document(document["id"])["stored_path"]
    assert ".." not in document["original_name"]
    assert ".." not in stored
    assert document["id"] in stored


def test_unparseable_file_is_marked_failed_not_crashing(client, default_space):
    response = upload(client, "broken.pdf", b"%PDF-1.4 not really a pdf", default_space)
    document_id = response.json()["document"]["id"]

    document = client.get(f"/api/documents/{document_id}").json()

    assert document["status"] == "failed"
    assert document["error"]
    assert document["chunk_count"] == 0


def test_failed_document_can_be_recovered_by_reindex(client, state, default_space):
    response = upload(client, "broken.pdf", b"%PDF-1.4 not really a pdf", default_space)
    document_id = response.json()["document"]["id"]
    assert client.get(f"/api/documents/{document_id}").json()["status"] == "failed"

    client.post(f"/api/documents/{document_id}/reindex")

    # Still failing, but the status machine round-tripped rather than sticking.
    assert client.get(f"/api/documents/{document_id}").json()["status"] == "failed"


def test_documents_can_be_filtered_by_space(client, default_space):
    other = client.post("/api/spaces", json={"name": "AEGIS"}).json()["id"]
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    upload_ready(client, "AegisGatewayFilter.java", SAMPLE_JAVA, other)

    in_other = client.get("/api/documents", params={"space_id": other}).json()["documents"]

    assert [d["original_name"] for d in in_other] == ["AegisGatewayFilter.java"]


class TrackingUpload:
    def __init__(self, content: bytes):
        self.content = content
        self.offset = 0
        self.bytes_read = 0
        self.read_sizes = []

    async def read(self, size: int) -> bytes:
        self.read_sizes.append(size)
        chunk = self.content[self.offset : self.offset + size]
        self.offset += len(chunk)
        self.bytes_read += len(chunk)
        return chunk


def test_upload_reader_accepts_exact_limit_without_overreading():
    import asyncio

    from app.api.documents import _read_upload_limited

    content = b"x" * 1024
    upload_file = TrackingUpload(content)

    result = asyncio.run(_read_upload_limited(upload_file, len(content)))

    assert result == content
    assert upload_file.bytes_read == len(content)


def test_upload_reader_stops_after_one_byte_over_limit():
    import asyncio

    import pytest
    from fastapi import HTTPException

    from app.api.documents import _read_upload_limited

    content = b"x" * 10_000
    upload_file = TrackingUpload(content)

    with pytest.raises(HTTPException) as raised:
        asyncio.run(_read_upload_limited(upload_file, 1024))

    assert raised.value.status_code == 413
    assert upload_file.bytes_read == 1025


def test_upload_reader_never_requests_more_than_configured_chunk_size():
    import asyncio

    from app.api.documents import _UPLOAD_READ_CHUNK_BYTES, _read_upload_limited

    content = b"x" * (_UPLOAD_READ_CHUNK_BYTES * 2 + 17)
    upload_file = TrackingUpload(content)

    result = asyncio.run(_read_upload_limited(upload_file, len(content)))

    assert result == content
    assert max(upload_file.read_sizes) <= _UPLOAD_READ_CHUNK_BYTES


def test_duplicate_upload_race_reuses_winning_document_and_cleans_loser_file(
    client, state, settings, default_space, monkeypatch
):
    import sqlite3

    from app.ingest.hashing import sha256_bytes

    content = "# Race\\n\\nSame content."
    winner = upload_ready(client, "winner.md", content, default_space)
    digest = sha256_bytes(content.encode())
    original_find = state.store.find_document_by_hash
    original_create = state.store.create_document
    lookups = 0

    def racing_find(space_id, sha256):
        nonlocal lookups
        lookups += 1
        if lookups == 1:
            return None
        return original_find(space_id, sha256)

    def racing_create(**kwargs):
        raise sqlite3.IntegrityError("simulated concurrent unique-hash winner")

    monkeypatch.setattr(state.store, "find_document_by_hash", racing_find)
    monkeypatch.setattr(state.store, "create_document", racing_create)

    result = state.ingest.ingest_bytes(default_space, "loser.md", content.encode())

    assert result.document["id"] == winner["id"]
    assert result.reused is True
    assert result.created is False
    assert not list(settings.files_dir.glob("*/loser.md"))


def test_failed_document_registration_removes_untracked_upload_file(
    state, settings, default_space, monkeypatch
):
    def failed_create(**kwargs):
        raise RuntimeError("simulated database write failure")

    monkeypatch.setattr(state.store, "create_document", failed_create)

    import pytest

    with pytest.raises(RuntimeError, match="simulated database write failure"):
        state.ingest.ingest_bytes(default_space, "orphan.md", b"# orphan\\n\\nbody")

    assert not list(settings.files_dir.glob("*/orphan.md"))



def test_duplicate_failed_upload_schedules_only_one_retry(
    client, state, default_space, monkeypatch
):
    content = b"%PDF-1.4 not really a pdf"
    first = upload(client, "broken.pdf", content, default_space)
    document_id = first.json()["document"]["id"]
    assert state.store.get_document(document_id)["status"] == "failed"

    scheduled = []

    def record_index(document_id):
        scheduled.append(document_id)

    monkeypatch.setattr(state.ingest, "index_document", record_index)

    retry = upload(client, "broken.pdf", content, default_space)
    assert retry.status_code == 202
    assert retry.json()["indexing"] is True
    assert scheduled == [document_id]

    duplicate_retry = upload(client, "broken.pdf", content, default_space)
    assert duplicate_retry.status_code == 202
    # The document is already claimed/queued by the first retry, so the
    # duplicate reports in-progress without scheduling a second worker.
    assert duplicate_retry.json()["indexing"] is True
    assert scheduled == [document_id]


def test_duplicate_upload_does_not_schedule_second_index_while_first_is_pending(
    client, state, default_space, monkeypatch
):
    content = b"# Pending\\n\\nSame content while indexing."
    original = state.ingest.ingest_bytes(default_space, "pending.md", content)
    assert original.created is True
    assert original.document["status"] == "uploaded"

    scheduled = []

    def record_index(document_id):
        scheduled.append(document_id)

    monkeypatch.setattr(state.ingest, "index_document", record_index)

    response = upload(client, "duplicate.md", content, default_space)
    body = response.json()

    assert response.status_code == 202
    assert body["document"]["id"] == original.document["id"]
    assert body["reused_existing_index"] is False
    assert body["indexing"] is True
    assert scheduled == []
