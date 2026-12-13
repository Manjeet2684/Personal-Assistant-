"""Deterministic citation correctness metrics for generated-answer evaluation.

This checks citation identifiers against the evidence IDs supplied to a model.
It does not prove that a cited passage semantically supports the nearby claim.
"""

from dataclasses import dataclass
import re

_CITATION = re.compile(r"\\[([0-9a-f]{6})\\]")


@dataclass(frozen=True)
class CitationEvaluation:
    cited_ids: tuple[str, ...]
    valid_ids: tuple[str, ...]
    unknown_ids: tuple[str, ...]
    missing_ids: tuple[str, ...]
    precision: float
    recall: float
    has_citations: bool


def evaluate_citations(
    answer: str,
    available_ids: list[str] | tuple[str, ...],
    expected_ids: list[str] | tuple[str, ...] | None = None,
) -> CitationEvaluation:
    """Measure citation-ID validity and coverage of expected supporting sources."""
    cited = tuple(dict.fromkeys(_CITATION.findall(answer)))
    available = set(available_ids)
    expected = set(available_ids if expected_ids is None else expected_ids)
    valid = tuple(identifier for identifier in cited if identifier in available)
    unknown = tuple(identifier for identifier in cited if identifier not in available)
    missing = tuple(sorted(expected - set(valid)))
    precision = len(valid) / len(cited) if cited else 0.0
    recall = len(set(valid) & expected) / len(expected) if expected else 1.0
    return CitationEvaluation(
        cited_ids=cited,
        valid_ids=valid,
        unknown_ids=unknown,
        missing_ids=missing,
        precision=precision,
        recall=recall,
        has_citations=bool(cited),
    )
