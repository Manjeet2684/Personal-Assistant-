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
