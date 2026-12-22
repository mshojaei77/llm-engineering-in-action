from __future__ import annotations

import argparse
from pathlib import Path

from rag_core.factory import build_default_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the framework-free PortableRAG pipeline.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--ingest-samples", action="store_true")
    parser.add_argument("--debug-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    pipeline = build_default_pipeline()

    if args.ingest_samples:
        docs_dir = Path(__file__).parent / "docs"
        for path in sorted(docs_dir.glob("*")):
            if path.suffix.lower() in {".md", ".txt", ".html", ".htm", ".pdf"}:
                result = pipeline.ingest_file(path.name, path.read_bytes())
                print(f"Ingested {result.source}: {result.chunk_count} chunks")

    if args.debug_only:
        debug = pipeline.debug_retrieve(args.question, top_k=args.top_k)
        print(debug)
        return

    result = pipeline.answer(args.question, top_k=args.top_k)
    print("\nAnswer:")
    print(result.answer)

    print("\nSources:")
    for source in result.sources:
        page = f", page {source.page}" if source.page else ""
        section = f", {source.section}" if source.section else ""
        print(f"- [{source.source_id}] {source.file}{page}{section}: {source.quote}")


if __name__ == "__main__":
    main()
