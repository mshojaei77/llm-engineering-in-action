from __future__ import annotations

from typing import Protocol

from rag_core.models import Chunk


class ChatModel(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate one answer from chat messages."""


class Embedder(Protocol):
    @property
    def dimension(self) -> int:
        """Return embedding vector dimension."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed many document chunks."""

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question."""


class VectorStore(Protocol):
    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks and their vectors."""

    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]:
        """Return the nearest chunks for the query vector."""

    def list_documents(self) -> list[str]:
        """Return known document IDs."""

    def list_chunks(self, doc_id: str) -> list[Chunk]:
        """Return chunks for one document."""

    def delete_document(self, doc_id: str) -> int:
        """Delete chunks for one document and return the count removed."""
