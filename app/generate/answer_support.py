"""Transparent lexical proxy for answer-to-evidence support evaluation.

This is an offline evaluation metric, not a semantic fact checker and not a
runtime safety gate. It measures how many non-stopword answer terms occur in
the supplied evidence; paraphrases can score poorly and copied terms can score
well without being logically entailed.
"""

from dataclasses import dataclass

from app.retrieve.lexical import content_terms, term_coverage, term_is_present


@dataclass(frozen=True)
class AnswerSupport:
    answer_terms: tuple[str, ...]
    supported_terms: tuple[str, ...]
    unsupported_terms: tuple[str, ...]
    coverage: float


def evaluate_answer_support(answer: str, evidence: str) -> AnswerSupport:
    """Return lexical answer-term coverage against the retrieved evidence."""
    terms = content_terms(answer)
    if not terms:
        return AnswerSupport((), (), (), 0.0)

    supported = tuple(term for term in terms if term_is_present(term, evidence))
    unsupported = tuple(term for term in terms if not term_is_present(term, evidence))
    return AnswerSupport(
        answer_terms=tuple(terms),
        supported_terms=supported,
        unsupported_terms=unsupported,
        coverage=term_coverage(terms, evidence),
    )
