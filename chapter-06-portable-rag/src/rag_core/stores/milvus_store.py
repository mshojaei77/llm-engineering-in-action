from __future__ import annotations

from dataclasses import replace

from rag_core.models import Chunk


class MilvusVectorStore:
    def __init__(self, *, uri: str, collection_name: str, dimension: int) -> None:
        from pymilvus import MilvusClient

        self.client = MilvusClient(uri=uri)
        self.collection_name = collection_name
        self.dimension = dimension
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            dimension=self.dimension,
            primary_field_name="id",
            vector_field_name="vector",
            metric_type="COSINE",
            auto_id=False,
        )

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        records = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            records.append(
                {
                    "id": chunk.chunk_id,
                    "vector": vector,
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page if chunk.page is not None else -1,
                    "section": chunk.section or "",
                    "token_count": chunk.token_count,
                    "content_hash": chunk.content_hash,
                    "created_at": chunk.created_at,
                }
            )

        ids = ", ".join(f'"{chunk.chunk_id}"' for chunk in chunks)
        self.client.delete(collection_name=self.collection_name, filter=f"id in [{ids}]")
        self.client.insert(collection_name=self.collection_name, data=records)

    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]:
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            anns_field="vector",
            limit=top_k,
            output_fields=[
                "doc_id",
                "chunk_id",
                "text",
                "source",
                "page",
                "section",
                "token_count",
                "content_hash",
                "created_at",
            ],
        )

        chunks: list[Chunk] = []
        for hit in results[0]:
            entity = hit.get("entity", {})
            page = entity.get("page")
            chunks.append(
                Chunk(
                    doc_id=entity["doc_id"],
                    chunk_id=entity["chunk_id"],
                    text=entity["text"],
                    source=entity["source"],
                    page=None if page == -1 else page,
                    section=entity.get("section") or None,
                    token_count=int(entity.get("token_count", 0)),
                    content_hash=entity.get("content_hash", ""),
                    created_at=entity.get("created_at", ""),
                    score=float(hit.get("distance", 0.0)),
                )
            )
        return chunks

    def list_documents(self) -> list[str]:
        rows = self.client.query(
            collection_name=self.collection_name,
            filter='doc_id != ""',
            output_fields=["doc_id"],
            limit=16384,
        )
        return sorted({row["doc_id"] for row in rows})

    def list_chunks(self, doc_id: str) -> list[Chunk]:
        rows = self.client.query(
            collection_name=self.collection_name,
            filter=f'doc_id == "{doc_id}"',
            output_fields=[
                "doc_id",
                "chunk_id",
                "text",
                "source",
                "page",
                "section",
                "token_count",
                "content_hash",
                "created_at",
            ],
            limit=16384,
        )
        return [_chunk_from_row(row) for row in rows]

    def delete_document(self, doc_id: str) -> int:
        rows = self.list_chunks(doc_id)
        self.client.delete(collection_name=self.collection_name, filter=f'doc_id == "{doc_id}"')
        return len(rows)


def _chunk_from_row(row: dict) -> Chunk:
    page = row.get("page")
    return Chunk(
        doc_id=row["doc_id"],
        chunk_id=row["chunk_id"],
        text=row["text"],
        source=row["source"],
        page=None if page == -1 else page,
        section=row.get("section") or None,
        token_count=int(row.get("token_count", 0)),
        content_hash=row.get("content_hash", ""),
        created_at=row.get("created_at", ""),
    )
