from __future__ import annotations

from rag_core.config import Settings, load_settings
from rag_core.pipeline import RagPipeline
from rag_core.providers.openai_compatible import OpenAICompatibleChatModel
from rag_core.providers.sentence_transformers import SentenceTransformerEmbedder
from rag_core.stores.memory_store import MemoryVectorStore
from rag_core.stores.milvus_store import MilvusVectorStore


def build_default_pipeline(settings: Settings | None = None) -> RagPipeline:
    settings = settings or load_settings()

    embedder = SentenceTransformerEmbedder(settings.embedding_model)
    chat_model = OpenAICompatibleChatModel(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )

    if settings.vector_store == "memory":
        vector_store = MemoryVectorStore()
    elif settings.vector_store == "milvus":
        vector_store = MilvusVectorStore(
            uri=settings.milvus_uri,
            collection_name=settings.collection_name,
            dimension=embedder.dimension,
        )
    else:
        raise ValueError(f"Unsupported VECTOR_STORE={settings.vector_store!r}")

    return RagPipeline(
        chat_model=chat_model,
        embedder=embedder,
        vector_store=vector_store,
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        top_k=settings.top_k,
        context_token_budget=settings.context_token_budget,
    )
