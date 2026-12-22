from __future__ import annotations

import argparse

from rag_langchain.chain import build_langchain_rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the optional LangChain PortableRAG chain.")
    parser.add_argument("question")
    args = parser.parse_args()

    chain = build_langchain_rag()
    print(chain.invoke(args.question))


if __name__ == "__main__":
    main()
