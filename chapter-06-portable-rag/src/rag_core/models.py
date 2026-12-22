from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None
    token_count: int = 0
    content_hash: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    score: float | None = None


@dataclass(frozen=True)
class Source:
    source_id: str
    chunk_id: str
    file: str
    page: int | None
    section: str | None
    quote: str
    score: float | None = None


@dataclass(frozen=True)
class RagResult:
    answer: str
    answerable: bool
    sources: list[Source]
    retrieved_chunks: list[Chunk]
    context: str


@dataclass(frozen=True)
class IngestResult:
    doc_id: str
    source: str
    chunk_count: int
