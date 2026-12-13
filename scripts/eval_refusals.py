"""End-to-end refusal-quality evaluation over the frozen retrieval dataset.

Uses deterministic fake embeddings and an offline fake LLM. Measures whether
answerable questions pass the evidence gate and whether no-answer questions are
refused with the standard message, no citations/sources, and zero LLM calls.
This does not evaluate semantic truthfulness of generated answers.
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.generate.refusal_eval import evaluate_refusal_quality  # noqa: E402
from app.models import ChatRequest  # noqa: E402
from app.state import AppState  # noqa: E402


def main() -> int:
    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))
    corpus = ROOT / dataset["corpus"]
    checks = []
    failed = []

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            embedding_provider="fake",
            llm_provider="fake",
            enable_query_rewrite=False,
        )
        state = AppState(settings)
        try:
            space_id = state.default_space_id
            for file in sorted(corpus.iterdir()):
                if not file.is_file():
                    continue
                result = state.ingest.ingest_bytes(space_id, file.name, file.read_bytes())
                state.ingest.index_document(result.document["id"])

            for item in dataset["items"]:
                before = state.llm.call_count
                result = asyncio.run(
                    state.chat.ask(
                        ChatRequest(message=item["question"], space_id=space_id),
                        request_id=f"refusal-eval-{item['id']}",
                    )
                )
                call_delta = state.llm.call_count - before
                check = evaluate_refusal_quality(
                    expected_refusal=not item["must_hit"],
                    answer=result.answer,
                    evidence_status=result.evidence_status,
                    source_count=len(result.sources),
                    llm_call_delta=call_delta,
                )
                checks.append((item["id"], check))
                if not check.passed:
                    failed.append(item["id"])
        finally:
            state.close()

    no_answer = [check for _, check in checks if check.expected_refusal]
    correct_refusals = sum(check.passed for check in no_answer)
    refusal_rate = correct_refusals / len(no_answer) if no_answer else 1.0
    answerable = [check for _, check in checks if not check.expected_refusal]
    false_refusals = sum(check.actual_refusal for check in answerable)

    print(f"{'question':<22}{'expected':<12}{'actual':<12}{'result':<10}issues")
    print("-" * 76)
    for item_id, check in checks:
        expected = "refuse" if check.expected_refusal else "answer"
        actual = "refuse" if check.actual_refusal else "grounded"
        print(
            f"{item_id:<22}{expected:<12}{actual:<12}"
            f"{'PASS' if check.passed else 'FAIL':<10}{', '.join(check.issues)}"
        )

    print(f"\ncorrect refusal quality: {refusal_rate:.2f} ({correct_refusals}/{len(no_answer)})")
    print(f"false refusals on answerable questions: {false_refusals}/{len(answerable)}")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
