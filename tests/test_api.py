from app.security import safe_filename
from tests.conftest import SAMPLE_MARKDOWN, upload_ready


def test_health_and_ready(client):
    assert client.get("/health").json()["status"] == "ok"

    ready = client.get("/ready").json()
    assert ready["status"] == "ready"
    assert ready["database"] is True
    assert ready["embedding_model"]
    assert "cosine_min" in ready


def test_every_response_carries_a_request_id(client):
    response = client.get("/health")

    assert response.headers["X-Request-Id"]


def test_default_space_exists(client):
    body = client.get("/api/spaces").json()

    assert body["default_space_id"]
    assert [s["name"] for s in body["spaces"]] == ["General"]


def test_space_lifecycle(client):
    created = client.post("/api/spaces", json={"name": "AEGIS"})
    assert created.status_code == 201
    space_id = created.json()["id"]

    assert client.post("/api/spaces", json={"name": "AEGIS"}).status_code == 409

    renamed = client.patch(f"/api/spaces/{space_id}", json={"name": "AEGIS Gateway"})
    assert renamed.json()["name"] == "AEGIS Gateway"

    assert client.delete(f"/api/spaces/{space_id}").status_code == 200
    assert client.patch(f"/api/spaces/{space_id}", json={"name": "x"}).status_code == 404


def test_default_space_cannot_be_deleted(client, default_space):
    assert client.delete(f"/api/spaces/{default_space}").status_code == 400


def test_deleting_space_removes_its_documents(client, state):
    space_id = client.post("/api/spaces", json={"name": "Temp"}).json()["id"]
    document = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, space_id)

    client.delete(f"/api/spaces/{space_id}")

    assert client.get(f"/api/documents/{document['id']}").status_code == 404
    assert state.store.count_chunks() == 0


def test_upload_to_unknown_space_is_404(client):
    response = client.post(
        "/api/documents",
        files={"file": ("a.md", b"# hi\n\nbody", "text/markdown")},
        data={"space_id": "no-such-space"},
    )

    assert response.status_code == 404


def test_errors_use_a_consistent_shape(client):
    body = client.get("/api/documents/missing").json()

    assert set(body) == {"error", "request_id"}


def test_unknown_conversation_is_404(client):
    assert client.get("/api/conversations/nope").status_code == 404


def test_safe_filename_strips_paths_and_control_characters():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Windows\\system32\\evil.txt") == "evil.txt"
    assert safe_filename("") == "upload"
    assert safe_filename("..") == "upload"
    assert "\n" not in safe_filename("we\nird.md")
