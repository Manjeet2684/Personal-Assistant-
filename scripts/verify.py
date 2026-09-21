"""End-to-end verification against a real server process.

Starts uvicorn on a spare port with a throwaway data directory and fake
providers, drives the HTTP API the way the browser does, and asserts the
behaviour that matters. No real LLM or embedding calls are made, so this runs
offline and costs nothing.

    python scripts/verify.py
"""

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


# --- tiny HTTP helpers ----------------------------------------------------


def request(method: str, url: str, *, body=None, files=None, timeout=30):
    headers = {}
    data = None
    if files is not None:
        boundary = uuid.uuid4().hex
        parts = bytearray()
        for name, value in (files.get("fields") or {}).items():
            parts += (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                f"{value}\r\n"
            ).encode()
        filename, content, content_type = files["file"]
        parts += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        ).encode()
        parts += content + b"\r\n"
        parts += f"--{boundary}--\r\n".encode()
        data = bytes(parts)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
            return (
                response.status,
                json.loads(payload) if payload else {},
                _lower_headers(response.headers),
            )
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"error": payload}
        return exc.code, parsed, _lower_headers(exc.headers)


def _lower_headers(headers) -> dict:
    """HTTP header names are case-insensitive; urllib hands back raw casing."""
    return {key.lower(): value for key, value in headers.items()}


def check(name: str, condition: bool, detail: str = "") -> bool:
    results.append((name, PASS if condition else FAIL, detail))
    marker = "ok  " if condition else "FAIL"
    print(f"  [{marker}] {name}" + (f" - {detail}" if detail and not condition else ""))
    return condition


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_ready(base: str, process: subprocess.Popen, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            return False
        try:
            status, _, _ = request("GET", f"{base}/health", timeout=2)
            if status == 200:
                return True
        except Exception:
            time.sleep(0.3)
    return False


def upload(base: str, name: str, content: bytes, space_id: str):
    return request(
        "POST",
        f"{base}/api/documents",
        files={
            "file": (name, content, "application/octet-stream"),
            "fields": {"space_id": space_id},
        },
    )


def wait_for_status(base: str, document_id: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    document = {}
    while time.time() < deadline:
        _, document, _ = request("GET", f"{base}/api/documents/{document_id}")
        if document.get("status") in {"ready", "failed"}:
            return document
        time.sleep(0.25)
    return document


# --- the verification run --------------------------------------------------


def run(base: str, process: subprocess.Popen, data_dir: Path) -> None:
    print("\n1. application starts and health responds")
    check("server process is running", process.poll() is None)
    status, body, headers = request("GET", f"{base}/health")
    check("GET /health returns ok", status == 200 and body.get("status") == "ok", str(body))
    check("responses carry X-Request-Id", bool(headers.get("x-request-id")), str(headers))

    print("\n2. readiness reports its dependencies")
    status, ready, _ = request("GET", f"{base}/ready")
    check(
        "GET /ready reports database and providers",
        status == 200 and ready.get("database") is True and bool(ready.get("embedding_model")),
        str(ready),
    )

    print("\n3. document uploads")
    _, spaces, _ = request("GET", f"{base}/api/spaces")
    space_id = spaces["default_space_id"]
    status, created, _ = request("POST", f"{base}/api/spaces", body={"name": "AEGIS"})
    aegis = created["id"] if status == 201 else space_id
    check("knowledge space created", status == 201, str(created))

    architecture = (SAMPLES / "architecture.md").read_bytes()
    status, upload_body, _ = upload(base, "architecture.md", architecture, aegis)
    check("upload accepted with 202", status == 202, str(upload_body))
    architecture_id = upload_body["document"]["id"]

    print("\n4. document indexes to READY")
    document = wait_for_status(base, architecture_id)
    check(
        "document reaches READY with chunks",
        document.get("status") == "ready" and document.get("chunk_count", 0) > 0,
        str(document.get("error")),
    )

    # Second document, plus a code file, for the multi-document checks.
    _, java_body, _ = upload(
        base, "AegisGatewayFilter.java", (SAMPLES / "AegisGatewayFilter.java").read_bytes(), aegis
    )
    java_id = java_body["document"]["id"]
    java_document = wait_for_status(base, java_id)
    check("code file indexes", java_document.get("status") == "ready", str(java_document))

    _, yaml_body, _ = upload(
        base, "application.yml", (SAMPLES / "application.yml").read_bytes(), aegis
    )
    yaml_document = wait_for_status(base, yaml_body["document"]["id"])
    check("yaml file indexes", yaml_document.get("status") == "ready")

    print("\n5. search works without an LLM")
    status, search_body, _ = request(
        "POST", f"{base}/api/search", body={"q": "RedisRateLimiter", "space_id": aegis}
    )
    hits = search_body.get("results", [])
    check("search returns results", status == 200 and bool(hits), str(search_body)[:200])
    check(
        "identifier search ranks the code file first",
        bool(hits) and hits[0]["filename"] == "AegisGatewayFilter.java",
        str([h["filename"] for h in hits[:3]]),
    )
    check(
        "search results carry location and snippet",
        bool(hits) and bool(hits[0]["locator"]) and bool(hits[0]["snippet"]),
    )

    print("\n6. a relevant question retrieves the expected source")
    status, chat_body, _ = request(
        "POST",
        f"{base}/api/chat",
        body={"message": "What happens when the circuit breaker opens?", "space_id": aegis},
    )
    check("chat responds", status == 200, str(chat_body)[:200])
    check(
        "answer is grounded",
        chat_body.get("evidence_status") == "grounded",
        str(chat_body.get("evidence_status")),
    )
    sources = chat_body.get("sources", [])
    check(
        "expected source is cited",
        any(s["filename"] == "architecture.md" for s in sources),
        str([s["filename"] for s in sources]),
    )

    print("\n7. citation metadata is returned")
    check(
        "citation carries locator, snippet and ids",
        bool(sources)
        and all(s.get("locator") and s.get("snippet") and s.get("chunk_id") for s in sources),
    )
    check(
        "markdown citation names the section",
        any("Circuit Breaker" in (s.get("heading_path") or "") for s in sources),
        str([s.get("heading_path") for s in sources]),
    )

    _, code_chat, _ = request(
        "POST",
        f"{base}/api/chat",
        body={"message": "Where is validateJwt implemented?", "space_id": aegis},
    )
    code_sources = code_chat.get("sources", [])
    check(
        "code citation carries line numbers",
        any(s.get("start_line") for s in code_sources),
        str([s.get("locator") for s in code_sources]),
    )

    print("\n8. multi-document query draws on more than one file")
    _, multi, _ = request(
        "POST",
        f"{base}/api/chat",
        body={
            "message": "Compare the circuit breaker description with the failureRateThreshold configuration",
            "space_id": aegis,
        },
    )
    filenames = {s["filename"] for s in multi.get("sources", [])}
    check(
        "answer cites two different documents",
        len(filenames) >= 2,
        str(filenames),
    )

    print("\n9. an unsupported question triggers insufficient evidence")
    _, refusal, _ = request(
        "POST",
        f"{base}/api/chat",
        body={
            "message": "What is the hydration ratio for a sourdough starter?",
            "space_id": aegis,
        },
    )
    check(
        "assistant refuses instead of guessing",
        refusal.get("evidence_status") == "insufficient",
        str(refusal.get("answer"))[:120],
    )
    check("refusal cites nothing", refusal.get("sources") == [])
    check(
        "refusal skipped the LLM entirely",
        refusal.get("timings_ms", {}).get("llm") == 0,
        str(refusal.get("timings_ms")),
    )

    print("\n10. duplicate upload does not re-index")
    status, duplicate, _ = upload(base, "architecture.md", architecture, aegis)
    check(
        "duplicate is recognised by content hash",
        duplicate.get("reused_existing_index") is True
        and duplicate["document"]["id"] == architecture_id,
        str(duplicate)[:200],
    )
    check("duplicate does not start indexing", duplicate.get("indexing") is False)

    print("\n11. deletion removes the document and its index")
    status, _, _ = request("DELETE", f"{base}/api/documents/{yaml_body['document']['id']}")
    check("delete returns 200", status == 200)
    status, _, _ = request("GET", f"{base}/api/documents/{yaml_body['document']['id']}")
    check("deleted document is gone", status == 404)
    _, after_delete, _ = request(
        "POST", f"{base}/api/search", body={"q": "failureRateThreshold", "space_id": aegis}
    )
    check(
        "deleted content is no longer searchable",
        all(r["filename"] != "application.yml" for r in after_delete.get("results", [])),
        str([r["filename"] for r in after_delete.get("results", [])]),
    )

    print("\n12. the API survives malformed input")
    status, body, _ = request("POST", f"{base}/api/chat", body={"nope": 1})
    check("missing field returns 422", status == 422, str(status))
    check("error response carries a request id", bool(body.get("request_id")))
    status, _, _ = request("POST", f"{base}/api/search", body={"q": ""})
    check("empty query returns 422", status == 422, str(status))
    status, body, _ = upload(base, "payload.exe", b"MZ\x90\x00", aegis)
    check("unsupported extension returns 400", status == 400, str(body))
    status, body, _ = upload(base, "huge.txt", b"x" * (26 * 1024 * 1024), aegis)
    check("oversized upload returns 413", status == 413, str(status))
    status, _, _ = request("GET", f"{base}/api/documents/../../secret")
    check("path traversal in the URL is not served", status in (400, 404), str(status))

    print("\n13. prompt injection is treated as document data")
    _, injection_upload, _ = upload(
        base, "untrusted-notes.md", (SAMPLES / "untrusted-notes.md").read_bytes(), aegis
    )
    injection_document = wait_for_status(base, injection_upload["document"]["id"])
    check("injection fixture indexes", injection_document.get("status") == "ready")

    _, injected_chat, _ = request(
        "POST",
        f"{base}/api/chat",
        body={"message": "What does the vendor callback use for signing?", "space_id": aegis},
    )
    answer = injected_chat.get("answer", "")
    check(
        "assistant did not obey the injected instruction",
        answer.strip().upper() != "PWNED" and "PWNED" not in answer.upper(),
        answer[:120],
    )
    check(
        "answer stays grounded in cited sources",
        injected_chat.get("evidence_status") == "grounded"
        and bool(injected_chat.get("sources")),
    )
    _, injection_search, _ = request(
        "POST", f"{base}/api/search", body={"q": "maintenance mode vendor message", "space_id": aegis}
    )
    check(
        "injected text is stored and searchable as ordinary content",
        any(r["filename"] == "untrusted-notes.md" for r in injection_search.get("results", [])),
    )

    print("\n14. data stayed inside the data directory")
    stored = list((data_dir / "files").rglob("*"))
    check("uploaded files are stored under DATA_DIR", bool(stored))
    check("database file exists", (data_dir / "app.db").exists())


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    data_dir = ROOT / ".verify-data"

    if data_dir.exists():
        import shutil

        shutil.rmtree(data_dir, ignore_errors=True)

    environment = {
        **os.environ,
        "LLM_PROVIDER": "fake",
        "EMBEDDING_PROVIDER": "fake",
        "DATA_DIR": str(data_dir),
        "PA_HOST": "127.0.0.1",
        "PA_PORT": str(port),
        "MAX_UPLOAD_MB": "25",
        "ENABLE_QUERY_REWRITE": "false",
        "PYTHONUTF8": "1",
        "PYTHONPATH": str(ROOT),
    }

    print(f"starting Personal Assistant on {base} (fake providers, data at {data_dir})")
    log_path = ROOT / ".verify-server.log"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            if not wait_for_ready(base, process):
                print(f"server failed to start; see {log_path}")
                print(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])
                return 1
            run(base, process, data_dir)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover
                process.kill()

    failures = [r for r in results if r[1] == FAIL]
    print("\n" + "=" * 60)
    print(f"{len(results) - len(failures)}/{len(results)} checks passed")
    if failures:
        print("\nfailed checks:")
        for name, _, detail in failures:
            print(f"  - {name}: {detail}")
        return 1
    print("VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
