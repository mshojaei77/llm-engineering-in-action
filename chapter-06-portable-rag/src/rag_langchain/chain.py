from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_milvus import Milvus
from langchain_openai import ChatOpenAI

from rag_core.config import Settings, load_settings


PROMPT = ChatPromptTemplate.from_template(
    """You are a company knowledge assistant.

Answer the user question using only the provided context.

Rules:
1. If the context does not contain the answer, say: "I don't know based on the provided documents."
2. Cite sources using the file and chunk identifiers shown in the context.
3. Do not invent policy details.
4. Keep the answer concise.

Context:
{context}

Question:
{question}
"""
)


def build_langchain_rag(settings: Settings | None = None):
    settings = settings or load_settings()

    embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    vector_store = Milvus(
        embedding_function=embeddings,
        collection_name=settings.collection_name,
        connection_args={"uri": settings.milvus_uri},
        text_field="text",
        vector_field="vector",
        auto_id=False,
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.top_k})
    llm = ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key or "not-needed",
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )

    return (
        {
            "context": retriever | format_documents,
            "question": RunnablePassthrough(),
        }
        | PROMPT
        | llm
        | StrOutputParser()
    )


def format_documents(documents) -> str:
    blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata
        source = metadata.get("source", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        page = metadata.get("page")
        section = metadata.get("section")
        parts = [f"[Source {index}]", f"file: {source}", f"chunk_id: {chunk_id}"]
        if page not in {None, -1}:
            parts.append(f"page: {page}")
        if section:
            parts.append(f"section: {section}")
        parts.append(f"text: {document.page_content}")
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)
