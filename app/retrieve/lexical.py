"""Lexical overlap between a question and a candidate chunk.

Cosine alone is a poor gate: its absolute scale differs per embedding model and
most models score unrelated text surprisingly high. Asking "how many of the
question's content words actually appear in this evidence?" is model
independent, cheap, and easy to explain when the assistant refuses to answer.
"""

import re

_TOKEN = re.compile(r"[A-Za-z0-9_]+")

# Question scaffolding carries no evidence, so it is excluded from coverage.
STOPWORDS = frozenset(
    """
a an the this that these those it its is are was were be been being am
do does did done doing have has had having can could should would will shall
may might must not no nor yes of in on at to for from by with about into over
under between across during after before and or but if then than so as such
i me my we our us you your he she they them their there here what which who
whom whose how why when where all any some each both few more most other same
only own too very just also again further please tell explain describe show
give list summarize summarise compare mean means use uses used using work
happens happen get gets got make makes made does_it thing things way ways
"""
    .split()
)

MIN_TERM_LENGTH = 3
PREFIX_MATCH_LENGTH = 4


def content_terms(query: str) -> list[str]:
    terms = []
    for token in _TOKEN.findall(query.lower()):
        if len(token) < MIN_TERM_LENGTH or token in STOPWORDS:
            continue
        terms.append(token)
    return list(dict.fromkeys(terms))


def term_is_present(term: str, text: str) -> bool:
    """Match a content term using the same exact/prefix rule as retrieval coverage."""
    haystack = set(_TOKEN.findall(text.lower()))
    if term in haystack:
        return True
    return len(term) >= PREFIX_MATCH_LENGTH and any(
        word.startswith(term) or term.startswith(word)
        for word in haystack
        if len(word) >= PREFIX_MATCH_LENGTH
    )


def term_coverage(query_terms: list[str], text: str) -> float:
    """Fraction of the question's content terms present in the text."""
    if not query_terms:
        return 0.0
    matched = sum(term_is_present(term, text) for term in query_terms)
    return matched / len(query_terms)
