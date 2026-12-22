from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional convenience only
    def load_dotenv() -> None:
        return None


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    return [
        " ".join(words[start : start + chunk_size])
        for start in range(0, len(words), step)
        if words[start : start + chunk_size]
    ]


def load_documents(corpus_dir: Path) -> dict[str, str]:
    documents: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.md")):
        documents[path.name] = path.read_text(encoding="utf-8")
    if not documents:
        raise ValueError(f"no markdown files found in {corpus_dir}")
    return documents


def load_eval_cases(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def index_paths(store_dir: Path, index_name: str) -> tuple[Path, Path]:
    return (
        store_dir / f"{index_name}.index",
        store_dir / f"{index_name}.metadata.json",
    )


def build_index(
    corpus_dir: Path,
    store_dir: Path,
    index_name: str,
    model_name: str,
    chunk_size: int,
    overlap: int,
) -> None:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    documents = load_documents(corpus_dir)
    model = SentenceTransformer(model_name)
    index_path, metadata_path = index_paths(store_dir, index_name)
    store_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[dict] = []

    for source_file, text in documents.items():
        for chunk_index, chunk in enumerate(chunk_words(text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                {
                    "source_file": source_file,
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )

    texts = [item["text"] for item in chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(index_path))
    metadata_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "chunk_size": chunk_size,
                "chunk_overlap": overlap,
                "items": chunks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Indexed {len(texts)} chunks from {len(documents)} documents into '{index_path.name}'.")


def search_collection(
    query: str,
    store_dir: Path,
    index_name: str,
    model_name: str,
    top_k: int,
) -> list[dict]:
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    index_path, metadata_path = index_paths(store_dir, index_name)
    model = SentenceTransformer(model_name)
    index = faiss.read_index(str(index_path))
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    items = payload["items"]

    query_vector = model.encode([query], normalize_embeddings=True)
    query_vector = np.asarray(query_vector, dtype="float32")
    scores, indices = index.search(query_vector, top_k)

    matches: list[dict] = []
    for score, row_id in zip(scores[0], indices[0]):
        if row_id < 0:
            continue
        item = items[row_id]
        matches.append(
            {
                "source_file": item["source_file"],
                "chunk_index": item["chunk_index"],
                "score": float(score),
                "text": item["text"],
            }
        )
    return matches


def hit_rate_at_k(results: list[list[str]], expected: list[set[str]], k: int) -> float:
    hits = 0
    for retrieved_sources, relevant_sources in zip(results, expected):
        if set(retrieved_sources[:k]) & relevant_sources:
            hits += 1
    return hits / len(expected) if expected else 0.0


def mrr(results: list[list[str]], expected: list[set[str]]) -> float:
    total = 0.0
    for retrieved_sources, relevant_sources in zip(results, expected):
        for rank, source in enumerate(retrieved_sources, start=1):
            if source in relevant_sources:
                total += 1 / rank
                break
    return total / len(expected) if expected else 0.0


def evaluate(
    eval_file: Path,
    store_dir: Path,
    index_name: str,
    model_name: str,
    top_k: int,
) -> None:
    cases = load_eval_cases(eval_file)
    retrieved: list[list[str]] = []
    expected: list[set[str]] = []

    for case in cases:
        matches = search_collection(
            query=case["query"],
            store_dir=store_dir,
            index_name=index_name,
            model_name=model_name,
            top_k=top_k,
        )
        retrieved_sources = [match["source_file"] for match in matches]
        retrieved.append(retrieved_sources)
        expected.append(set(case["relevant_sources"]))

        print(f"\nQuery: {case['query']}")
        for match in matches:
            print(
                f"[{match['source_file']}] score={match['score']:.4f} "
                f"chunk={match['chunk_index']} -> {match['text']}"
            )

    print(f"\nHit Rate@3: {hit_rate_at_k(retrieved, expected, k=3):.3f}")
    print(f"MRR: {mrr(retrieved, expected):.3f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local semantic search workbench.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Chunk, embed, and store the corpus.")
    ingest_parser.add_argument("--corpus-dir", help="Directory containing markdown files.")

    search_parser = subparsers.add_parser("search", help="Run a query against the vector store.")
    search_parser.add_argument("query", help="Query text.")
    search_parser.add_argument("--top-k", type=int, default=3, help="Number of results to return.")

    eval_parser = subparsers.add_parser("evaluate", help="Run retrieval evaluation.")
    eval_parser.add_argument("--eval-file", help="Path to evaluation JSON.")
    eval_parser.add_argument("--top-k", type=int, default=3, help="Number of results to score.")

    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    store_dir = Path(os.getenv("FAISS_STORE_DIR", "faiss_store"))
    index_name = os.getenv("INDEX_NAME", "support_docs")
    corpus_dir = Path(args.corpus_dir or os.getenv("CORPUS_DIR", "sample_corpus"))
    eval_file = Path(getattr(args, "eval_file", None) or os.getenv("EVAL_FILE", "eval_queries.json"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "40"))
    overlap = int(os.getenv("CHUNK_OVERLAP", "10"))

    if args.command == "ingest":
        build_index(
            corpus_dir=corpus_dir,
            store_dir=store_dir,
            index_name=index_name,
            model_name=model_name,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        return

    if args.command == "search":
        matches = search_collection(
            query=args.query,
            store_dir=store_dir,
            index_name=index_name,
            model_name=model_name,
            top_k=args.top_k,
        )
        for match in matches:
            print(
                f"[{match['source_file']}] score={match['score']:.4f} "
                f"chunk={match['chunk_index']} -> {match['text']}"
            )
        return

    if args.command == "evaluate":
        evaluate(
            eval_file=eval_file,
            store_dir=store_dir,
            index_name=index_name,
            model_name=model_name,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
