from app.generate.refusal_eval import evaluate_refusal_quality
from app.retrieve.grounding import INSUFFICIENT_EVIDENCE_MESSAGE


def test_expected_refusal_requires_standard_message_no_sources_and_no_llm_call():
    result = evaluate_refusal_quality(
        expected_refusal=True,
        answer=INSUFFICIENT_EVIDENCE_MESSAGE,
        evidence_status="insufficient",
        source_count=0,
        llm_call_delta=0,
    )

    assert result.passed
    assert result.actual_refusal
    assert result.issues == ()


def test_missing_refusal_is_reported_for_unanswerable_question():
    result = evaluate_refusal_quality(
        expected_refusal=True,
        answer="The migration framework is Flyway.",
        evidence_status="grounded",
        source_count=1,
        llm_call_delta=1,
    )

    assert not result.passed
    assert "missing_refusal" in result.issues
    assert "llm_called_despite_refusal" in result.issues


def test_refusal_with_sources_or_llm_call_fails_quality_check():
    result = evaluate_refusal_quality(
        expected_refusal=True,
        answer=INSUFFICIENT_EVIDENCE_MESSAGE,
        evidence_status="insufficient",
        source_count=1,
        llm_call_delta=1,
    )

    assert not result.passed
    assert "refusal_has_sources" in result.issues
    assert "llm_called_despite_refusal" in result.issues


def test_unexpected_refusal_on_answerable_question_is_reported():
    result = evaluate_refusal_quality(
        expected_refusal=False,
        answer=INSUFFICIENT_EVIDENCE_MESSAGE,
        evidence_status="insufficient",
        source_count=0,
        llm_call_delta=0,
    )

    assert not result.passed
    assert "unexpected_refusal" in result.issues
