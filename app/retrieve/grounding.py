"""Evidence gate.

Runs before the LLM. If the retrieved evidence is too weak the model is never
called at all - that is what makes the refusal deterministic rather than a
polite request in a prompt.
"""

from dataclasses import dataclass

from app.models import RetrievalOutcome

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I couldn't find sufficient evidence in the indexed sources to answer that."
)


# At least half the question's content words must appear in one chunk for the
# evidence to count as lexically relevant.
COVERAGE_MIN = 0.5


@dataclass
class GateDecision:
    sufficient: bool
    reason: str


def evaluate_evidence(
    outcome: RetrievalOutcome, *, cosine_min: float, require_chunks: int = 1
) -> GateDecision:
    if len(outcome.hits) < require_chunks:
        return GateDecision(False, "no_chunks")

    # An exact identifier or filename match is specific evidence. Embeddings are
    # unreliable for identifiers, so this bypasses the similarity floor.
    if outcome.strong_keyword_hits > 0:
        return GateDecision(True, "keyword_match")

    if outcome.max_coverage >= COVERAGE_MIN:
        return GateDecision(True, "lexical_match")

    if outcome.max_cosine >= cosine_min:
        return GateDecision(True, "semantic_match")

    return GateDecision(False, "weak_evidence")
