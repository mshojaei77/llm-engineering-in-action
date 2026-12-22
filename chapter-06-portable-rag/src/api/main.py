from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_core.factory import build_default_pipeline
from rag_core.pipeline import RagPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


class DebugRetrieveRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    return build_default_pipeline()


app = FastAPI(title="PortableRAG", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename")

    raw = await file.read()
    try:
        result = get_pipeline().ingest_file(file.filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "doc_id": result.doc_id,
        "source": result.source,
        "chunk_count": result.chunk_count,
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, object]:
    result = get_pipeline().answer(request.question, top_k=request.top_k)
    return {
        "answer": result.answer,
        "answerable": result.answerable,
        "sources": [source.__dict__ for source in result.sources],
        "retrieved_chunks": [
            {
                "score": chunk.score,
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "page": chunk.page,
                "section": chunk.section,
                "text": chunk.text,
            }
            for chunk in result.retrieved_chunks
        ],
    }


@app.post("/debug/retrieve")
def debug_retrieve(request: DebugRetrieveRequest) -> dict[str, object]:
    return get_pipeline().debug_retrieve(request.question, top_k=request.top_k)


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    return {"documents": get_pipeline().list_documents()}


@app.get("/chunks/{doc_id}")
def list_chunks(doc_id: str) -> dict[str, object]:
    chunks = get_pipeline().list_chunks(doc_id)
    return {"doc_id": doc_id, "chunks": [chunk.__dict__ for chunk in chunks]}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict[str, object]:
    deleted = get_pipeline().delete_document(doc_id)
    return {"doc_id": doc_id, "deleted_chunks": deleted}
