from __future__ import annotations

import math
from dataclasses import replace

from rag_core.models import Chunk


class MemoryVectorStore:
    def __init__(self) -> None:
        self._records: list[tuple[Chunk, list[float]]] = []

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        incoming_ids = {chunk.chunk_id for chunk in chunks}
        self._records = [
            (chunk, vector) for chunk, vector in self._records if chunk.chunk_id not in incoming_ids
        ]
        self._records.extend(zip(chunks, vectors, strict=True))

    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]:
        scored = [
            (cosine_similarity(query_vector, vector), chunk) for chunk, vector in self._records
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [replace(chunk, score=score) for score, chunk in scored[:top_k]]

    def list_documents(self) -> list[str]:
        return sorted({chunk.doc_id for chunk, _ in self._records})

    def list_chunks(self, doc_id: str) -> list[Chunk]:
        return [chunk for chunk, _ in self._records if chunk.doc_id == doc_id]

    def delete_document(self, doc_id: str) -> int:
        before = len(self._records)
        self._records = [(chunk, vector) for chunk, vector in self._records if chunk.doc_id != doc_id]
        return before - len(self._records)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")

    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
