from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

DocumentStatus = Literal["uploaded", "parsing", "indexing", "ready", "failed"]
EvidenceStatus = Literal["grounded", "insufficient"]


# --- internal dataclasses -------------------------------------------------


@dataclass
class ParsedChunk:
    """A chunk produced by a parser/chunker, before it is persisted."""

    text: str
    source_kind: str
    heading_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol_name: str | None = None
    language: str | None = None


@dataclass
class ParsedDocument:
    chunks: list[ParsedChunk]
    page_count: int | None = None


@dataclass
class SourceRef:
    document_id: str
    chunk_id: str
    filename: str
    space_id: str
    locator: str
    snippet: str
    page_start: int | None = None
    page_end: int | None = None
    heading_path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol_name: str | None = None

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "filename": self.filename,
            "space_id": self.space_id,
            "locator": self.locator,
            "snippet": self.snippet,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "heading_path": self.heading_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "symbol_name": self.symbol_name,
        }


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    space_id: str
    filename: str
    text: str
    score: float
    cosine: float | None = None
    coverage: float = 0.0
    fts_rank: int | None = None
    source_kind: str = "prose"
    heading_path: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    symbol_name: str | None = None
    language: str | None = None


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RetrievalOutcome:
    hits: list[Hit] = field(default_factory=list)
    max_cosine: float = 0.0
    fts_hits: int = 0
    # Chunks matched by an exact identifier/filename from the query. Unlike a
    # bare FTS hit (which common words trigger on any corpus) this is specific
    # enough to justify answering when semantic similarity is low.
    strong_keyword_hits: int = 0
    # Best fraction of the question's content words found in any retrieved chunk.
    max_coverage: float = 0.0


# --- API models -----------------------------------------------------------


class SpaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class SpaceRename(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class SearchRequest(BaseModel):
    q: str = Field(min_length=1, max_length=2000)
    space_id: str | None = None
    document_ids: list[str] | None = None
    k: int = Field(default=10, ge=1, le=50)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    space_id: str | None = None
    document_ids: list[str] | None = None
