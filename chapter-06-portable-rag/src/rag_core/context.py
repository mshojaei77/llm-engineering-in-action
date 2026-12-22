from __future__ import annotations

from rag_core.models import Chunk, Source


def short_quote(text: str, limit: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


def build_context(chunks: list[Chunk], token_budget: int) -> tuple[str, list[Source]]:
    seen: set[str] = set()
    selected: list[Chunk] = []
    used_tokens = 0

    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        seen.add(chunk.chunk_id)

        if selected and used_tokens + chunk.token_count > token_budget:
            break

        selected.append(chunk)
        used_tokens += chunk.token_count

    blocks: list[str] = []
    sources: list[Source] = []

    for index, chunk in enumerate(selected, start=1):
        source_id = f"Source {index}"
        page = f"\npage: {chunk.page}" if chunk.page is not None else ""
        section = f"\nsection: {chunk.section}" if chunk.section else ""
        blocks.append(
            f"[{source_id}]\n"
            f"file: {chunk.source}{page}{section}\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"text: {chunk.text}"
        )
        sources.append(
            Source(
                source_id=source_id,
                chunk_id=chunk.chunk_id,
                file=chunk.source,
                page=chunk.page,
                section=chunk.section,
                quote=short_quote(chunk.text),
                score=chunk.score,
            )
        )

    return "\n\n".join(blocks), sources
