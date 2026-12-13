"""Benchmark the real local FastEmbed/ONNX model and application retrieval path.

Unlike scripts/benchmark.py, this intentionally loads the configured ONNX model.
The first run may download model files. Subsequent runs use the local FastEmbed
cache and can run offline. No LLM provider is constructed or called.

Run:
    python scripts/benchmark_onnx.py --iterations 30
    python scripts/benchmark_onnx.py --model BAAI/bge-small-en-v1.5 --iterations 50

Reported model-load time includes FastEmbed initialization and its dimension
probe. Query latency includes the BGE query instruction prefix. Batch throughput
measures embedding passages, while retrieval latency includes query embedding,
SQLite/FTS and ranking. These are separate measurements, not additive estimates.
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
from app.providers.fastembed_embeddings import FastEmbedProvider  # noqa: E402
from app.state import AppState  # noqa: E402


def percentile(values_ms: list[float], percent: float) -> float:
    if not values_ms:
        raise ValueError("percentile requires at least one sample")
    if not 0 < percent <= 100:
        raise ValueError("percent must be in (0, 100]")
    ordered = sorted(values_ms)
    rank = max(1, int((percent / 100) * len(ordered) + 0.999999))
    return ordered[min(rank - 1, len(ordered) - 1)]


def summarize(values_ms: list[float]) -> dict:
    if not values_ms:
        raise ValueError("cannot summarize an empty sample")
    return {
        "samples": len(values_ms),
        "min_ms": round(min(values_ms), 3),
        "median_ms": round(statistics.median(values_ms), 3),
        "p95_ms": round(percentile(values_ms, 95), 3),
        "max_ms": round(max(values_ms), 3),
    }


def timed_call(callable_):
    started = time.perf_counter()
    result = callable_()
    return result, (time.perf_counter() - started) * 1000


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.iterations < 2:
        parser.error("--iterations must be at least 2")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
    corpus = ROOT / dataset["corpus"]
    files = [path for path in sorted(corpus.iterdir()) if path.is_file()]
    queries = [item["question"] for item in dataset["items"] if item["must_hit"]]
    passages = [
        path.read_text(encoding="utf-8", errors="replace")[:4000]
        for path in files
    ]
    if not passages:
        raise RuntimeError(f"No benchmark passages found in {corpus}")

    embedder = FastEmbedProvider(args.model)
    _, model_load_ms = timed_call(embedder.load)

    # Warm the ONNX runtime separately; do not include first-inference startup
    # in the steady-state latency distribution.
    _, first_query_ms = timed_call(lambda: embedder.embed_query(queries[0]))
    embedder.embed_query(queries[0])

    query_samples = []
    for index in range(args.iterations):
        _, elapsed = timed_call(lambda q=queries[index % len(queries)]: embedder.embed_query(q))
        if index > 0:
            query_samples.append(elapsed)

    batch = (passages * ((args.batch_size + len(passages) - 1) // len(passages)))[:args.batch_size]
    embedder.embed_texts(batch)  # warm batch path
    batch_samples = []
    for _ in range(args.iterations):
        vectors, elapsed = timed_call(lambda: embedder.embed_texts(batch))
        batch_samples.append(elapsed)
    total_passages = len(batch) * len(batch_samples)
    batch_total_ms = sum(batch_samples)
    passage_throughput = (
        total_passages / (batch_total_ms / 1000) if batch_total_ms > 0 else 0.0
    )

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            embedding_provider="fastembed",
            embedding_model=args.model,
            llm_provider="fake",
            enable_query_rewrite=False,
        )
        state = AppState(settings, embedder=embedder)
        space_id = state.default_space_id

        ingestion_samples = []
        for path in files:
            _, elapsed = timed_call(
                lambda p=path: _ingest_one(state, space_id, p)
            )
            ingestion_samples.append(elapsed)

        # Warm retrieval before measuring steady-state requests.
        for query in queries:
            state.retriever.search(query, k=8)

        retrieval_samples = []
        for index in range(args.iterations):
            query = queries[index % len(queries)]
            _, elapsed = timed_call(lambda q=query: state.retriever.search(q, k=8))
            if index > 0:
                retrieval_samples.append(elapsed)

        result = {
            "benchmark": "real-fastembed-onnx-local",
            "warning": (
                "Results describe this machine/runtime and this small samples corpus. "
                "They are not production-scale or cross-machine performance claims."
            ),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor() or "not-reported",
                "embedding_model": embedder.model_name,
                "embedding_dimensions": embedder.dim,
                "llm_calls": 0,
            },
            "workload": {
                "files": len(files),
                "chunks": state.store.count_chunks(),
                "answerable_queries": len(queries),
                "iterations": args.iterations,
                "passage_batch_size": len(batch),
            },
            "model_load_ms": round(model_load_ms, 3),
            "first_query_inference_ms": round(first_query_ms, 3),
            "steady_query_embedding_ms": summarize(query_samples),
            "passage_batch_embedding_ms": summarize(batch_samples),
            "passage_throughput_per_second": round(passage_throughput, 2),
            "ingestion_per_file_ms": summarize(ingestion_samples),
            "warm_retrieval_per_query_ms": summarize(retrieval_samples),
        }
        state.close()

    print(json.dumps(result, indent=2))
    return 0


def _ingest_one(state: AppState, space_id: str, path: Path) -> None:
    result = state.ingest.ingest_bytes(space_id, path.name, path.read_bytes())
    state.ingest.index_document(result.document["id"])
    document = state.store.get_document(result.document["id"])
    if not document or document["status"] != "ready":
        raise RuntimeError(f"Indexing failed for {path.name}: {document}")


if __name__ == "__main__":
    raise SystemExit(main())
