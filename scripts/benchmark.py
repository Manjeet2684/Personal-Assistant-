"""Reproducible local microbenchmark for ingestion and retrieval.

Uses deterministic fake embeddings to avoid model downloads and provider costs.
Results measure application/SQLite overhead under this synthetic workload only;
they are not a substitute for benchmarks with the production embedding model.
Run: python scripts/benchmark.py --iterations 30
"""

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.state import AppState  # noqa: E402


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile, returned in milliseconds by the caller."""
    if not values:
        raise ValueError("percentile requires at least one sample")
    if not 0 < percent <= 100:
        raise ValueError("percent must be in (0, 100]")
    ordered = sorted(values)
    index = max(0, int((percent / 100) * len(ordered) + 0.999999) - 1)
    return ordered[index]


def summarize(samples_ms: list[float]) -> dict:
    return {
        "samples": len(samples_ms),
        "min_ms": round(min(samples_ms), 3),
        "median_ms": round(statistics.median(samples_ms), 3),
        "p95_ms": round(percentile(samples_ms, 95), 3),
        "max_ms": round(max(samples_ms), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=30)
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error("--iterations must be at least 2")

    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
    corpus = ROOT / dataset["corpus"]
    files = [p for p in sorted(corpus.iterdir()) if p.is_file()]
    queries = [item["question"] for item in dataset["items"] if item["must_hit"]]

    with tempfile.TemporaryDirectory() as tmp:
        state = AppState(
            Settings(
                data_dir=Path(tmp),
                embedding_provider="fake",
                llm_provider="fake",
                enable_query_rewrite=False,
            )
        )
        space_id = state.default_space_id

        ingestion_ms = []
        for path in files:
            started = time.perf_counter()
            result = state.ingest.ingest_bytes(
                space_id, path.name, path.read_bytes()
            )
            state.ingest.index_document(result.document["id"])
            ingestion_ms.append((time.perf_counter() - started) * 1000)

        # One unreported pass warms SQLite and Python code paths.
        for query in queries:
            state.retriever.search(query, k=8)

        retrieval_ms = []
        for iteration in range(args.iterations):
            for query in queries:
                started = time.perf_counter()
                state.retriever.search(query, k=8)
                elapsed = (time.perf_counter() - started) * 1000
                if iteration > 0:
                    retrieval_ms.append(elapsed)

        result = {
            "benchmark": "synthetic-local-microbenchmark",
            "warning": (
                "Fake embeddings only; values are not representative of the "
                "production embedding model or user hardware."
            ),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor() or "not-reported",
                "embedding_model": state.embedder.model_name,
            },
            "workload": {
                "files": len(files),
                "chunks": state.store.count_chunks(),
                "answerable_queries": len(queries),
                "retrieval_iterations": args.iterations - 1,
            },
            "ingestion_per_file_ms": summarize(ingestion_ms),
            "warm_retrieval_per_query_ms": summarize(retrieval_ms),
        }
        state.close()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
