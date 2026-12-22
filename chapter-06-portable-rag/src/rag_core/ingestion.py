from __future__ import annotations

import hashlib
import re
from io import BytesIO
from pathlib import Path

from rag_core.models import Chunk


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def estimate_tokens(text: str) -> int:
    # A simple estimate is enough for the starter kit. Production systems should use the
    # tokenizer that matches the target model.
    return max(1, len(text.split()))


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def slugify(value: str) -> str:
    stem = Path(value).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")
    return stem or "document"


def load_text_from_bytes(filename: str, raw: bytes) -> list[tuple[str, int | None, str | None]]:
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(raw))
        pages: list[tuple[str, int | None, str | None]] = []
        for index, page in enumerate(reader.pages, start=1):
            pages.append((page.extract_text() or "", index, None))
        return pages

    text = raw.decode("utf-8", errors="replace")

    if suffix in {".html", ".htm"}:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return [(soup.get_text(" "), None, None)]

    if suffix in {".md", ".markdown"}:
        return split_markdown_sections(text)

    return [(text, None, None)]


def split_markdown_sections(text: str) -> list[tuple[str, int | None, str | None]]:
    sections: list[tuple[str, int | None, str | None]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
        if heading:
            if current_lines:
                sections.append(("\n".join(current_lines), None, current_title))
                current_lines = []
            current_title = heading.group(1).strip()
        else:
            current_lines.append(line)

    if current_lines:
        sections.append(("\n".join(current_lines), None, current_title))

    return sections or [(text, None, None)]


def split_text_by_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def chunks_from_file(
    filename: str,
    raw: bytes,
    *,
    chunk_size: int = 300,
    overlap: int = 60,
) -> list[Chunk]:
    doc_id = slugify(filename)
    chunks: list[Chunk] = []

    for text, page, section in load_text_from_bytes(filename, raw):
        cleaned = normalize_text(text)
        for local_text in split_text_by_words(cleaned, chunk_size, overlap):
            index = len(chunks) + 1
            page_part = f"p{page:03d}" if page is not None else "p000"
            chunk_id = f"{doc_id}:{page_part}:c{index:03d}"
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    text=local_text,
                    source=filename,
                    page=page,
                    section=section,
                    token_count=estimate_tokens(local_text),
                    content_hash=content_hash(local_text),
                )
            )

    return chunks
