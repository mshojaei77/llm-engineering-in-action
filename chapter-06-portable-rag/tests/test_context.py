from rag_core.context import build_context
from rag_core.models import Chunk


def test_build_context_labels_sources_and_deduplicates_chunks() -> None:
    chunk = Chunk(
        doc_id="remote-policy",
        chunk_id="remote-policy:p000:c001",
        text="International remote work requires HR and Legal approval.",
        source="remote-policy.md",
        section="International Remote Work",
        token_count=8,
        score=0.91,
    )

    context, sources = build_context([chunk, chunk], token_budget=100)

    assert context.count("[Source 1]") == 1
    assert "HR and Legal approval" in context
    assert len(sources) == 1
    assert sources[0].source_id == "Source 1"


def test_build_context_honors_token_budget_after_first_chunk() -> None:
    chunks = [
        Chunk("a", "a:c1", "one two three", "a.md", token_count=3),
        Chunk("b", "b:c1", "four five six", "b.md", token_count=3),
    ]

    context, sources = build_context(chunks, token_budget=4)

    assert "a.md" in context
    assert "b.md" not in context
    assert len(sources) == 1
