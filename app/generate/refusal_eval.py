"""Quality checks for deterministic evidence-gate refusals.

This evaluates refusal behaviour, not semantic correctness of generated answers.
A refusal is correct only when the frozen dataset expects no answer and the
chat pipeline returns the standard refusal without sources or an LLM call.
"""

from dataclasses import dataclass

from app.retrieve.grounding import INSUFFICIENT_EVIDENCE_MESSAGE


@dataclass(frozen=True)
class RefusalQuality:
    expected_refusal: bool
    actual_refusal: bool
    passed: bool
    issues: tuple[str, ...]


def evaluate_refusal_quality(
    *,
    expected_refusal: bool,
    answer: str,
    evidence_status: str,
    source_count: int,
    llm_call_delta: int,
) -> RefusalQuality:
    """Check expected refusal/answer outcome and refusal side-effect invariants."""
    actual_refusal = evidence_status == "insufficient"
    issues: list[str] = []

    if actual_refusal != expected_refusal:
        issues.append("unexpected_refusal" if actual_refusal else "missing_refusal")

    if expected_refusal:
        if answer != INSUFFICIENT_EVIDENCE_MESSAGE:
            issues.append("nonstandard_refusal_message")
        if source_count:
            issues.append("refusal_has_sources")
        if llm_call_delta:
            issues.append("llm_called_despite_refusal")
    elif evidence_status != "grounded":
        issues.append("answerable_question_not_grounded")

    return RefusalQuality(
        expected_refusal=expected_refusal,
        actual_refusal=actual_refusal,
        passed=not issues,
        issues=tuple(issues),
    )
