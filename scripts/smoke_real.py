"""Manual smoke test against the real embedding model.

verify.py deliberately uses fake providers so it runs offline and free. This
script exercises the path that actually ships: fastembed loading on a background
indexing thread inside uvicorn. The LLM stays fake unless an API key is present.

    python scripts/smoke_real.py
"""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.verify import free_port, request, upload, wait_for_ready, wait_for_status  # noqa: E402


def main() -> int:
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    data_dir = ROOT / ".smoke-real-data"
    shutil.rmtree(data_dir, ignore_errors=True)

    environment = {
        **os.environ,
        "EMBEDDING_PROVIDER": "fastembed",
        "LLM_PROVIDER": os.environ.get("LLM_PROVIDER", "fake"),
        "DATA_DIR": str(data_dir),
        "ENABLE_QUERY_REWRITE": "false",
        "PYTHONPATH": str(ROOT),
        "PYTHONUTF8": "1",
    }

    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT),
        env=environment,
    )
    failures = 0
    try:
        if not wait_for_ready(base, process, timeout=120):
            print("server did not start")
            return 1

        _, spaces, _ = request("GET", f"{base}/api/spaces")
        space_id = spaces["default_space_id"]

        started = time.time()
        for file in sorted((ROOT / "samples").iterdir()):
            _, body, _ = upload(base, file.name, file.read_bytes(), space_id)
            document = wait_for_status(base, body["document"]["id"], timeout=180)
            state = document.get("status")
            print(f"  {file.name:<28} {state} ({document.get('chunk_count')} chunks)")
            failures += state != "ready"
        print(f"indexed in {time.time() - started:.1f}s with the real model")

        _, ready, _ = request("GET", f"{base}/ready")
        print(f"\n/ready: model={ready['embedding_model']} loaded={ready['embedding_model_loaded']} "
              f"cosine_min={ready['cosine_min']} chunks={ready['stats']['chunks']}")
        failures += not ready["embedding_model_loaded"]

        checks = [
            ("RedisRateLimiter", "AegisGatewayFilter.java"),
            ("what port does AEGIS expose", "README.md"),
            ("what happens if Redis goes down", "architecture.md"),
            ("which role can create payments", "security.md"),
            ("failureRateThreshold", "application.yml"),
        ]
        print("\nsearch (real embeddings):")
        for query, expected in checks:
            _, body, _ = request("POST", f"{base}/api/search", body={"q": query, "k": 5})
            names = [r["filename"] for r in body["results"]]
            ok = expected in names[:3]
            failures += not ok
            print(f"  [{'ok  ' if ok else 'FAIL'}] {query:<34} -> {', '.join(names[:3]) or '(none)'}")

        print("\ngrounding:")
        for question, expected_status in [
            ("What happens when the circuit breaker opens?", "grounded"),
            ("What is the hydration ratio for a sourdough starter?", "insufficient"),
            ("Which Kafka topics does the payment consumer subscribe to?", "insufficient"),
        ]:
            _, body, _ = request("POST", f"{base}/api/chat", body={"message": question})
            actual = body.get("evidence_status")
            ok = actual == expected_status
            failures += not ok
            print(f"  [{'ok  ' if ok else 'FAIL'}] {actual:<13} {question}")
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()

    print("\nSMOKE PASSED" if not failures else f"\nSMOKE FAILED ({failures} problems)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
