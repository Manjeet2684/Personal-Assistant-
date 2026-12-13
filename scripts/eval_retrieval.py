"""Retrieval quality harness.

Indexes samples/ into a throwaway database and measures retrieval against the
frozen questions in eval/dataset.json. No LLM is involved: this measures whether
the right evidence reaches the model, which is the part that decides whether an
answer can be correct at all.

    python scripts/eval_retrieval.py                 # real embedding model
    python scripts/eval_retrieval.py --fake          # offline, no model download

Exits non-zero if hit@8 on the must-hit questions drops below --min-hit.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.retrieve.grounding import evaluate_evidence  # noqa: E402
from app.state import AppState  # noqa: E402


def load_dataset(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ranking_metrics(retrieved: list[str], expected_files: list[str]) -> tuple[int, float, float]:
    """Return hit@1, reciprocal rank of first expected source, and source recall."""
    expected = set(expected_files)
    if not expected:
        return 0, 0.0, 0.0
    first_rank = next(
        (rank for rank, filename in enumerate(retrieved, start=1) if filename in expected),
        None,
    )
    hit_at_1 = int(bool(retrieved) and retrieved[0] in expected)
    reciprocal_rank = 1.0 / first_rank if first_rank is not None else 0.0
    source_recall = len(expected.intersection(retrieved)) / len(expected)
    return hit_at_1, reciprocal_rank, source_recall


def index_corpus(state: AppState, corpus: Path) -> list[str]:
    space_id = state.default_space_id
    indexed = []
    for file in sorted(corpus.iterdir()):
        if not file.is_file():
            continue
        result = state.ingest.ingest_bytes(space_id, file.name, file.read_bytes())
        state.ingest.index_document(result.document["id"])
        document = state.store.get_document(result.document["id"])
        if document["status"] != "ready":
            print(f"  ! {file.name}: {document['error']}")
            continue
        indexed.append(file.name)
    return indexed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "dataset.json"))
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--min-hit", type=float, default=0.8)
    parser.add_argument("--fake", action="store_true", help="use deterministic fake embeddings")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    dataset = load_dataset(Path(args.dataset))
    corpus = ROOT / dataset["corpus"]

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            embedding_provider="fake" if args.fake else "fastembed",
            llm_provider="fake",
            enable_query_rewrite=False,
        )
        state = AppState(settings)
        print(f"embeddings: {state.embedder.model_name}  cosine_min: {state.cosine_min}")
        print(f"indexing {corpus}...")
        indexed = index_corpus(state, corpus)
        print(f"indexed {len(indexed)} files, {state.store.count_chunks()} chunks\n")

        must_hit = [i for i in dataset["items"] if i["must_hit"]]
        no_answer = [i for i in dataset["items"] if not i["must_hit"]]

        hits_at_k = 0
        hits_at_3 = 0
        hits_at_1 = 0
        reciprocal_rank_total = 0.0
        recall_total = 0.0
        rows = []

        for item in must_hit:
            outcome = state.retriever.search(item["question"], k=args.k)
            retrieved = [h.filename for h in outcome.hits]
            expected = set(item["expected_files"])
            hit = bool(expected & set(retrieved))
            hit3 = bool(expected & set(retrieved[:3]))
            hit1, reciprocal_rank, recall = ranking_metrics(retrieved, item["expected_files"])

            hits_at_k += hit
            hits_at_3 += hit3
            hits_at_1 += hit1
            reciprocal_rank_total += reciprocal_rank
            recall_total += recall
            rows.append((item["id"], hit, hit3, hit1, reciprocal_rank, recall, retrieved[:3]))

        refusals = 0
        refusal_rows = []
        for item in no_answer:
            outcome = state.retriever.search(item["question"], k=args.k)
            decision = evaluate_evidence(outcome, cosine_min=state.cosine_min)
            refused = not decision.sufficient
            refusals += refused
            refusal_rows.append(
                (item["id"], refused, decision.reason, round(outcome.max_cosine, 3),
                 round(outcome.max_coverage, 2), [h.filename for h in outcome.hits[:2]])
            )

        state.close()

    print(
        f"{'question':<22}{'hit@' + str(args.k):<8}{'hit@3':<8}"
        f"{'hit@1':<8}{'RR':<8}{'recall':<9}top results"
    )
    print("-" * 88)
    for item_id, hit, hit3, hit1, reciprocal_rank, recall, top in rows:
        print(
            f"{item_id:<22}{'yes' if hit else 'NO':<8}{'yes' if hit3 else 'no':<8}"
            f"{'yes' if hit1 else 'no':<8}{reciprocal_rank:<8.2f}{recall:<9.2f}{', '.join(top)}"
        )

    print(f"\n{'no-answer question':<22}{'refused':<10}{'reason':<16}{'cos':<7}{'cov':<6}top results")
    print("-" * 88)
    for item_id, refused, reason, cosine, coverage, top in refusal_rows:
        print(f"{item_id:<22}{'yes' if refused else 'NO':<10}{reason:<16}{cosine:<7}{coverage:<6}{', '.join(top)}")

    hit_rate = hits_at_k / len(must_hit)
    hit3_rate = hits_at_3 / len(must_hit)
    hit1_rate = hits_at_1 / len(must_hit)
    mean_reciprocal_rank = reciprocal_rank_total / len(must_hit)
    source_recall = recall_total / len(must_hit)
    refusal_rate = refusals / len(no_answer) if no_answer else 1.0

    print(f"\nhit@{args.k}:            {hit_rate:.2f}  ({hits_at_k}/{len(must_hit)})")
    print(f"hit@3:            {hit3_rate:.2f}")
    print(f"hit@1:            {hit1_rate:.2f}")
    print(f"MRR@{args.k}:           {mean_reciprocal_rank:.2f}")
    print(f"source recall:    {source_recall:.2f}")
    print(f"refusal on no-answer questions: {refusal_rate:.2f}  ({refusals}/{len(no_answer)})")

    failed = []
    if hit_rate < args.min_hit:
        failed.append(f"hit@{args.k} {hit_rate:.2f} < {args.min_hit}")
    if refusal_rate < 1.0:
        failed.append(f"refusal rate {refusal_rate:.2f} < 1.00")

    if failed:
        print("\nFAILED: " + "; ".join(failed))
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
