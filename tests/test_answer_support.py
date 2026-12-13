from app.generate.answer_support import evaluate_answer_support


def test_answer_terms_are_measured_against_retrieved_evidence():
    result = evaluate_answer_support(
        "The gateway returns HTTP 503 when the circuit breaker opens.",
        "When the circuit breaker is open, the gateway returns HTTP 503 immediately.",
    )

    assert result.coverage == 1.0
    assert result.unsupported_terms == ()


def test_unsupported_answer_terms_are_reported():
    result = evaluate_answer_support(
        "The gateway returns HTTP 503 after three retries.",
        "When the circuit breaker is open, the gateway returns HTTP 503 immediately.",
    )

    assert "retries" in result.unsupported_terms
    assert result.coverage < 1.0


def test_empty_or_stopword_only_answer_has_zero_coverage():
    result = evaluate_answer_support("It is and the", "The gateway returns HTTP 503.")

    assert result.coverage == 0.0
    assert result.answer_terms == ()
    assert result.unsupported_terms == ()


def test_support_metric_uses_light_prefix_matching():
    result = evaluate_answer_support(
        "The gateway exposes endpoints.",
        "The gateway expose an endpoint.",
    )

    assert result.coverage == 1.0
