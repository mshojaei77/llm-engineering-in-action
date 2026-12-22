from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus

from rag_core.config import Settings, load_settings
from rag_core.ingestion import chunks_from_file


def ingest_paths(paths: list[Path], settings: Settings | None = None) -> int:
    settings = settings or load_settings()
    documents: list[Document] = []

    for path in paths:
        chunks = chunks_from_file(
            path.name,
            path.read_bytes(),
            chunk_size=settings.chunk_size_tokens,
            overlap=settings.chunk_overlap_tokens,
        )
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk.text,
                    metadata={
                        "doc_id": chunk.doc_id,
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                        "page": chunk.page if chunk.page is not None else -1,
                        "section": chunk.section or "",
                        "token_count": chunk.token_count,
                        "content_hash": chunk.content_hash,
                        "created_at": chunk.created_at,
                    },
                )
            )

    if not documents:
        return 0

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    Milvus.from_documents(
        documents,
        embedding=embeddings,
        collection_name=settings.collection_name,
        connection_args={"uri": settings.milvus_uri},
        drop_old=False,
        auto_id=True,
    )
    return len(documents)
