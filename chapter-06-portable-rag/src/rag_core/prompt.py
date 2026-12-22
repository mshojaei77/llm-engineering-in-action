from __future__ import annotations


INSUFFICIENT_CONTEXT_ANSWER = "I don't know based on the provided documents."


def build_rag_messages(question: str, context: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a company knowledge assistant. Answer using only the provided "
                "context. Cite every factual claim with source labels such as [Source 1]. "
                f'If the context is insufficient, say exactly: "{INSUFFICIENT_CONTEXT_ANSWER}" '
                "Do not invent policies, numbers, dates, names, or source labels."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{question}",
        },
    ]
