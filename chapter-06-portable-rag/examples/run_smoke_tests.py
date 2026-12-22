from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_core.factory import build_default_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run basic PortableRAG smoke tests.")
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).parent / "smoke_tests.json",
    )
    parser.add_argument("--ingest-samples", action="store_true")
    args = parser.parse_args()

    pipeline = build_default_pipeline()

    if args.ingest_samples:
        docs_dir = Path(__file__).parent / "docs"
        for path in sorted(docs_dir.glob("*")):
            if path.suffix.lower() in {".md", ".txt", ".html", ".htm", ".pdf"}:
                result = pipeline.ingest_file(path.name, path.read_bytes())
                print(f"Ingested {result.source}: {result.chunk_count} chunks")

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    failures = 0

    for case in cases:
        result = pipeline.answer(case["question"])
        source_files = {source.file for source in result.sources}
        expected_source = case["expected_source"]
        source_ok = expected_source is None or expected_source in source_files
        answerable_ok = result.answerable == case["answerable"]
        has_sources_ok = bool(result.sources) if case["answerable"] else True
        ok = source_ok and answerable_ok and has_sources_ok

        if not ok:
            failures += 1

        status = "PASS" if ok else "FAIL"
        print(
            f"{status} | {case['question']} | "
            f"answerable={result.answerable} | sources={sorted(source_files)}"
        )

    if failures:
        raise SystemExit(f"{failures} smoke test(s) failed")

    print("All smoke tests passed")


if __name__ == "__main__":
    main()
