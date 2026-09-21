from app.ingest import parsers
from app.ingest.chunkers.code import chunk_code
from app.ingest.chunkers.markdown import chunk_markdown
from tests.conftest import SAMPLE_JAVA, SAMPLE_MARKDOWN
from tests.pdf_builder import build_pdf


def test_pdf_chunks_carry_page_numbers(tmp_path, sample_pdf):
    path = tmp_path / "doc.pdf"
    path.write_bytes(sample_pdf)

    parsed = parsers.parse(path, ".pdf", "doc.pdf")

    assert parsed.page_count == 2
    assert {c.page_start for c in parsed.chunks} == {1, 2}
    assert all(c.source_kind == "pdf" for c in parsed.chunks)
    page_two = next(c for c in parsed.chunks if c.page_start == 2)
    assert "circuit breaker" in page_two.text.lower()


def test_pdf_without_text_fails_clearly(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(build_pdf([" "]))

    try:
        parsers.parse(path, ".pdf", "empty.pdf")
    except parsers.ParseError as exc:
        assert "OCR" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ParseError for a text-free PDF")


def test_markdown_keeps_heading_path():
    chunks = chunk_markdown(SAMPLE_MARKDOWN)

    paths = {c.heading_path for c in chunks}
    assert "AEGIS Architecture > Circuit Breaker" in paths
    assert "AEGIS Architecture > Redis Dependency" in paths
    assert all(c.source_kind == "markdown" for c in chunks)


def test_markdown_does_not_split_small_code_fence():
    text = "# Title\n\nIntro line.\n\n```java\nclass A {\n  void b() {}\n}\n```\n"

    chunks = chunk_markdown(text)

    fenced = [c for c in chunks if "```" in c.text]
    assert len(fenced) == 1
    assert fenced[0].text.count("```") == 2
    assert "void b() {}" in fenced[0].text


def test_code_chunks_have_line_ranges_and_symbol():
    chunks = chunk_code(SAMPLE_JAVA, ".java", "AegisGatewayFilter.java")

    assert chunks
    assert all(c.source_kind == "code" for c in chunks)
    assert all(c.language == "java" for c in chunks)
    assert all(c.start_line and c.end_line and c.end_line >= c.start_line for c in chunks)
    assert any(c.symbol_name == "AegisGatewayFilter" for c in chunks)


def test_large_code_file_is_windowed_with_line_numbers():
    body = "\n".join(f"int value{i} = {i};" for i in range(600))

    chunks = chunk_code(body, ".java", "Big.java")

    assert len(chunks) > 1
    assert chunks[0].start_line == 1
    # Windows overlap so context is not lost across the boundary.
    assert chunks[1].start_line < chunks[0].end_line
    assert chunks[-1].end_line == 600


def test_yaml_is_parsed_as_code(tmp_path):
    path = tmp_path / "application.yml"
    path.write_text("server:\n  port: 8080\n", encoding="utf-8")

    parsed = parsers.parse(path, ".yml", "application.yml")

    assert parsed.chunks[0].language == "yaml"
    assert "8080" in parsed.chunks[0].text


def test_encoding_fallback_does_not_crash(tmp_path):
    path = tmp_path / "latin.txt"
    path.write_bytes("Configuración del gateway".encode("cp1252"))

    parsed = parsers.parse(path, ".txt", "latin.txt")

    assert "gateway" in parsed.chunks[0].text


def test_malformed_pdf_raises_parse_error(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nthis is not a real pdf body")

    try:
        parsers.parse(path, ".pdf", "broken.pdf")
    except parsers.ParseError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ParseError for malformed PDF")
