from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "openrouter"
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    llm_model: str = "replace_me"
    llm_temperature: float | None = None
    llm_max_tokens: int = 700
    embedding_provider: str = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    vector_store: str = "milvus"
    milvus_uri: str = "http://localhost:19530"
    collection_name: str = "company_docs"
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 60
    top_k: int = 5
    context_token_budget: int = 1600
    log_level: str = "INFO"
    upload_dir: str = "data/uploads"


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "openrouter"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "replace_me"),
        llm_temperature=float(os.environ["LLM_TEMPERATURE"]) if os.getenv("LLM_TEMPERATURE") else None,
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "700")),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "sentence_transformers"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        vector_store=os.getenv("VECTOR_STORE", "milvus"),
        milvus_uri=os.getenv("MILVUS_URI", "http://localhost:19530"),
        collection_name=os.getenv("COLLECTION_NAME", "company_docs"),
        chunk_size_tokens=int(os.getenv("CHUNK_SIZE_TOKENS", "300")),
        chunk_overlap_tokens=int(os.getenv("CHUNK_OVERLAP_TOKENS", "60")),
        top_k=int(os.getenv("TOP_K", "5")),
        context_token_budget=int(os.getenv("CONTEXT_TOKEN_BUDGET", "1600")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        upload_dir=os.getenv("UPLOAD_DIR", "data/uploads"),
    )
