import pytest

from app.ingest import parsers
from tests.conftest import upload_ready

docx = pytest.importorskip("docx", reason="python-docx is an optional SHOULD-ship dependency")

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def build_docx(path):
    document = docx.Document()
    document.add_heading("Payment Service", level=1)
    document.add_paragraph("The service settles payments against the ledger.")
    document.add_heading("Idempotency", level=2)
    document.add_paragraph(
        "Every request carries an idempotency key. Replaying a key returns the original "
        "result instead of creating a second payment."
    )
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Header"
    table.rows[0].cells[1].text = "Idempotency-Key"
    document.save(str(path))
    return path


def test_docx_headings_become_heading_paths(tmp_path):
    path = build_docx(tmp_path / "payments.docx")

    parsed = parsers.parse(path, ".docx", "payments.docx")

    paths = {c.heading_path for c in parsed.chunks}
    assert "Payment Service" in paths
    assert "Payment Service > Idempotency" in paths


def test_docx_table_text_is_indexed(tmp_path):
    path = build_docx(tmp_path / "payments.docx")

    parsed = parsers.parse(path, ".docx", "payments.docx")

    assert any("Idempotency-Key" in c.text for c in parsed.chunks)


def test_docx_uploads_and_is_searchable(client, default_space, tmp_path):
    path = build_docx(tmp_path / "payments.docx")

    document = upload_ready(client, "payments.docx", path.read_bytes(), default_space)

    assert document["chunk_count"] > 0
    results = client.post("/api/search", json={"q": "idempotency key replay"}).json()["results"]
    assert results
    assert results[0]["filename"] == "payments.docx"


def test_docx_mime_mismatch_is_rejected(client, default_space):
    response = client.post(
        "/api/documents",
        files={"file": ("fake.docx", b"not a docx at all", "text/plain")},
        data={"space_id": default_space},
    )

    assert response.status_code == 400


def test_corrupt_docx_is_marked_failed(client, default_space):
    response = client.post(
        "/api/documents",
        files={"file": ("broken.docx", b"PK\x03\x04 corrupt", DOCX_MIME)},
        data={"space_id": default_space},
    )
    document_id = response.json()["document"]["id"]

    assert client.get(f"/api/documents/{document_id}").json()["status"] == "failed"
