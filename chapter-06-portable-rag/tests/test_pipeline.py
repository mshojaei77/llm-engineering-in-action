from rag_core.models import Chunk
from rag_core.pipeline import RagPipeline
from rag_core.stores.memory_store import MemoryVectorStore


class ToyEmbedder:
    @property
    def dimension(self) -> int:
        return 3

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            float("remote" in lower or "country" in lower),
            float("meal" in lower or "travel" in lower),
            float("insurance" in lower),
        ]


class EchoChatModel:
    def generate(self, messages: list[dict[str, str]]) -> str:
        content = messages[-1]["content"]
        if "HR and Legal" in content:
            return "Employees need HR and Legal approval for international remote work [Source 1]."
        return "I don't know based on the provided documents."


def test_pipeline_answers_with_retrieved_context() -> None:
    store = MemoryVectorStore()
    pipeline = RagPipeline(
        chat_model=EchoChatModel(),
        embedder=ToyEmbedder(),
        vector_store=store,
        chunk_size=50,
        chunk_overlap=5,
    )
    chunk = Chunk(
        doc_id="remote-policy",
        chunk_id="remote-policy:p000:c001",
        text="International remote work requires HR and Legal approval.",
        source="remote-policy.md",
        section="International Remote Work",
        token_count=8,
    )
    store.add_chunks([chunk], [[1.0, 0.0, 0.0]])

    result = pipeline.answer("Can I work remotely from another country?")

    assert result.answerable is True
    assert "[Source 1]" in result.answer
    assert result.sources[0].file == "remote-policy.md"


def test_pipeline_debug_retrieve_returns_chunk_previews() -> None:
    store = MemoryVectorStore()
    store.add_chunks(
        [
            Chunk(
                doc_id="travel-policy",
                chunk_id="travel-policy:p000:c001",
                text="Meals during business travel are reimbursed up to 75 USD per day.",
                source="travel-policy.md",
                token_count=11,
            )
        ],
        [[0.0, 1.0, 0.0]],
    )
    pipeline = RagPipeline(
        chat_model=EchoChatModel(),
        embedder=ToyEmbedder(),
        vector_store=store,
    )

    debug = pipeline.debug_retrieve("What meals are reimbursed during travel?")

    assert debug["chunks"][0]["source"] == "travel-policy.md"
