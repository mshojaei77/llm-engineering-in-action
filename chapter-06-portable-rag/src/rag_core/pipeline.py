from __future__ import annotations

from rag_core.context import build_context
from rag_core.ingestion import chunks_from_file
from rag_core.interfaces import ChatModel, Embedder, VectorStore
from rag_core.models import Chunk, IngestResult, RagResult
from rag_core.prompt import INSUFFICIENT_CONTEXT_ANSWER, build_rag_messages


class RagPipeline:
    def __init__(
        self,
        *,
        chat_model: ChatModel,
        embedder: Embedder,
        vector_store: VectorStore,
        chunk_size: int = 300,
        chunk_overlap: int = 60,
        top_k: int = 5,
        context_token_budget: int = 1600,
    ) -> None:
        self.chat_model = chat_model
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.context_token_budget = context_token_budget

    def ingest_file(self, filename: str, raw: bytes) -> IngestResult:
        chunks = chunks_from_file(
            filename,
            raw,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No text chunks could be created from {filename}")

        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        self.vector_store.add_chunks(chunks, vectors)
        return IngestResult(doc_id=chunks[0].doc_id, source=filename, chunk_count=len(chunks))

    def retrieve(self, question: str, top_k: int | None = None) -> list[Chunk]:
        query_vector = self.embedder.embed_query(question)
        return self.vector_store.search(query_vector, top_k or self.top_k)

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        context_token_budget: int | None = None,
    ) -> RagResult:
        retrieved = self.retrieve(question, top_k=top_k)
        context, sources = build_context(
            retrieved,
            token_budget=context_token_budget or self.context_token_budget,
        )

        if not context:
            return RagResult(
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                answerable=False,
                sources=[],
                retrieved_chunks=[],
                context="",
            )

        messages = build_rag_messages(question, context)
        answer = self.chat_model.generate(messages).strip()
        answerable = not answer.lower().startswith(INSUFFICIENT_CONTEXT_ANSWER.lower())

        return RagResult(
            answer=answer,
            answerable=answerable,
            sources=sources,
            retrieved_chunks=retrieved,
            context=context,
        )

    def debug_retrieve(self, question: str, top_k: int | None = None) -> dict[str, object]:
        chunks = self.retrieve(question, top_k=top_k)
        return {
            "query": question,
            "top_k": top_k or self.top_k,
            "chunks": [
                {
                    "score": chunk.score,
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "source": chunk.source,
                    "page": chunk.page,
                    "section": chunk.section,
                    "text_preview": " ".join(chunk.text.split())[:260],
                }
                for chunk in chunks
            ],
        }

    def list_documents(self) -> list[str]:
        return self.vector_store.list_documents()

    def list_chunks(self, doc_id: str) -> list[Chunk]:
        return self.vector_store.list_chunks(doc_id)

    def delete_document(self, doc_id: str) -> int:
        return self.vector_store.delete_document(doc_id)
