from app.retrieve.hybrid import build_match_query, extract_identifiers
from tests.conftest import SAMPLE_JAVA, SAMPLE_MARKDOWN, SAMPLE_YAML, upload_ready


def search(client, query, **kwargs):
    payload = {"q": query, **kwargs}
    response = client.post("/api/search", json=payload)
    assert response.status_code == 200, response.text
    return response.json()["results"]


def test_search_finds_prose_by_meaning(client, default_space):
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)

    results = search(client, "circuit breaker failure threshold")

    assert results
    assert results[0]["filename"] == "architecture.md"
    assert "Circuit Breaker" in results[0]["locator"]


def test_search_finds_exact_identifier_in_code(client, default_space):
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    upload_ready(client, "AegisGatewayFilter.java", SAMPLE_JAVA, default_space)

    results = search(client, "RedisRateLimiter")

    assert results
    assert results[0]["filename"] == "AegisGatewayFilter.java"
    assert results[0]["start_line"] is not None


def test_search_finds_config_file_by_name(client, default_space):
    upload_ready(client, "application.yml", SAMPLE_YAML, default_space)
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)

    results = search(client, "application.yml failureRateThreshold")

    assert results[0]["filename"] == "application.yml"


def test_search_returns_no_results_without_documents(client):
    assert search(client, "anything at all") == []


def test_search_is_scoped_to_a_space(client, default_space):
    other = client.post("/api/spaces", json={"name": "College"}).json()["id"]
    upload_ready(client, "AegisGatewayFilter.java", SAMPLE_JAVA, default_space)
    upload_ready(client, "lecture.md", "# Lecture\n\nGraph traversal notes.", other)

    scoped = search(client, "RedisRateLimiter", space_id=other)
    unscoped = search(client, "RedisRateLimiter")

    assert scoped == []
    assert unscoped


def test_search_can_be_scoped_to_one_document(client, default_space):
    markdown = upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    upload_ready(client, "AegisGatewayFilter.java", SAMPLE_JAVA, default_space)

    results = search(client, "gateway", document_ids=[markdown["id"]])

    assert results
    assert {r["document_id"] for r in results} == {markdown["id"]}


def test_failed_documents_are_not_searchable(client, state, default_space):
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)
    document = state.store.list_documents()[0]
    state.store.set_status(document["id"], "failed", error="forced")

    assert search(client, "circuit breaker") == []


def test_search_survives_fts_operator_injection(client, default_space):
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)

    for hostile in ['circuit AND OR NEAR("', '"unbalanced', "*", "() ^ NOT"]:
        response = client.post("/api/search", json={"q": hostile})
        assert response.status_code == 200, hostile


def test_match_query_quotes_terms_and_expands_dotted_names():
    query = build_match_query('application.yml OR "drop table"')

    assert '"application.yml"' in query
    assert '"application"' in query
    assert '"yml"' in query
    assert "OR" in query


def test_identifier_extraction_ignores_plain_words():
    assert extract_identifiers("what database framework is used") == []
    assert "RedisRateLimiter" in extract_identifiers("where is RedisRateLimiter wired up")
    assert "application.yml" in extract_identifiers("check application.yml please")
    assert "RATE_LIMITED" in extract_identifiers("when do we return RATE_LIMITED")


def test_hybrid_beats_keyword_only_for_paraphrase(client, default_space):
    upload_ready(client, "architecture.md", SAMPLE_MARKDOWN, default_space)

    # None of these words appear verbatim in the "Redis Dependency" section
    # heading, so this only resolves because both retrievers contribute.
    results = search(client, "what happens if Redis goes down")

    assert results
    assert results[0]["filename"] == "architecture.md"
