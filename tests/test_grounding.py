from app.models import Hit, RetrievalOutcome
from app.retrieve.grounding import evaluate_evidence
from app.retrieve.lexical import content_terms, term_coverage


def hit(text: str = "body", coverage: float = 0.0) -> Hit:
    return Hit(
        chunk_id="c1",
        document_id="d1",
        space_id="s1",
        filename="f.md",
        text=text,
        score=1.0,
        coverage=coverage,
    )


def test_no_hits_is_insufficient():
    decision = evaluate_evidence(RetrievalOutcome(), cosine_min=0.5)

    assert not decision.sufficient
    assert decision.reason == "no_chunks"


def test_identifier_match_passes_despite_low_similarity():
    outcome = RetrievalOutcome(hits=[hit()], max_cosine=0.05, strong_keyword_hits=1)

    decision = evaluate_evidence(outcome, cosine_min=0.62)

    assert decision.sufficient
    assert decision.reason == "keyword_match"


def test_lexical_overlap_passes_despite_low_similarity():
    outcome = RetrievalOutcome(hits=[hit(coverage=0.75)], max_cosine=0.1, max_coverage=0.75)

    decision = evaluate_evidence(outcome, cosine_min=0.62)

    assert decision.sufficient
    assert decision.reason == "lexical_match"


def test_high_similarity_alone_passes():
    outcome = RetrievalOutcome(hits=[hit()], max_cosine=0.9, max_coverage=0.0)

    decision = evaluate_evidence(outcome, cosine_min=0.62)

    assert decision.sufficient
    assert decision.reason == "semantic_match"


def test_weak_evidence_is_refused():
    outcome = RetrievalOutcome(hits=[hit()], max_cosine=0.2, max_coverage=0.2)

    decision = evaluate_evidence(outcome, cosine_min=0.62)

    assert not decision.sufficient
    assert decision.reason == "weak_evidence"


def test_content_terms_drop_question_scaffolding():
    assert content_terms("What happens when the circuit breaker opens?") == [
        "circuit",
        "breaker",
        "opens",
    ]
    assert content_terms("How does it work?") == []


def test_term_coverage_is_a_fraction_with_light_stemming():
    terms = content_terms("What port does AEGIS expose?")

    assert term_coverage(terms, "AEGIS exposes port 8080 for HTTP traffic.") == 1.0
    assert term_coverage(terms, "Completely unrelated sentence about bread.") == 0.0
    assert 0.0 < term_coverage(terms, "The port is configurable.") < 1.0
