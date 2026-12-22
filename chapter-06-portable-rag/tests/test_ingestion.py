from rag_core.ingestion import chunks_from_file


def test_chunks_from_markdown_preserves_section_metadata() -> None:
    raw = b"# Policy\n\nGeneral text.\n\n## Remote Work\n\nRemote work needs approval."

    chunks = chunks_from_file("handbook.md", raw, chunk_size=10, overlap=2)

    assert chunks
    assert chunks[0].doc_id == "handbook"
    assert chunks[0].source == "handbook.md"
    assert any(chunk.section == "Remote Work" for chunk in chunks)


def test_chunks_from_file_rejects_invalid_overlap() -> None:
    raw = b"one two three"

    try:
        chunks_from_file("notes.txt", raw, chunk_size=2, overlap=2)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("expected invalid overlap to raise ValueError")
