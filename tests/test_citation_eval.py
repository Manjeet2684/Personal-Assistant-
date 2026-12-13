from app.generate.citation_eval import evaluate_citations


def test_valid_citations_are_counted_and_cover_expected_sources():
    result = evaluate_citations(
        "The gateway uses a circuit breaker [a1b2c3].",
        available_ids=["a1b2c3", "d4e5f6"],
        expected_ids=["a1b2c3"],
    )

    assert result.valid_ids == ("a1b2c3",)
    assert result.unknown_ids == ()
    assert result.missing_ids == ()
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.has_citations


def test_fabricated_citation_id_is_reported_as_unknown():
    result = evaluate_citations(
        "The gateway uses retries [ffffff].",
        available_ids=["a1b2c3"],
        expected_ids=["a1b2c3"],
    )

    assert result.valid_ids == ()
    assert result.unknown_ids == ("ffffff",)
    assert result.precision == 0.0
    assert result.recall == 0.0


def test_missing_citation_is_reported_even_when_evidence_exists():
    result = evaluate_citations(
        "The gateway returns HTTP 503 when open.",
        available_ids=["a1b2c3"],
        expected_ids=["a1b2c3"],
    )

    assert result.cited_ids == ()
    assert result.missing_ids == ("a1b2c3",)
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert not result.has_citations


def test_partial_citation_coverage_and_duplicate_ids_are_deduplicated():
    result = evaluate_citations(
        "The first claim [a1b2c3]. Another claim [a1b2c3] [ffffff].",
        available_ids=["a1b2c3", "d4e5f6"],
        expected_ids=["a1b2c3", "d4e5f6"],
    )

    assert result.cited_ids == ("a1b2c3", "ffffff")
    assert result.valid_ids == ("a1b2c3",)
    assert result.unknown_ids == ("ffffff",)
    assert result.missing_ids == ("d4e5f6",)
    assert result.precision == 0.5
    assert result.recall == 0.5
