# LLM Engineering in Action

Companion projects for [LLM Engineering in Action](https://mshojaei77.github.io/book/), formerly *LLMs: From Foundation to Production*.

| Chapter | Project |
| --- | --- |
| 1 | [Generation lab](chapter-01-generation-lab/) |
| 2 | [Model selection workbench](chapter-02-model-selection-workbench/) |
| 3 | [Streaming chatbot](chapter-03-chatbot/) |
| 4 | [Ticket triage](chapter-04-ticket-triage/) |
| 5 | [Semantic search](chapter-05-semantic-search/) |
| 6 | [Portable RAG](chapter-06-portable-rag/) |

Each directory contains setup instructions and dependencies. Chapters 3 and 4 require an API key for live model calls. Chapter 5 downloads an embedding model on first use. Chapter 6 includes offline tests using a memory store and test doubles. Its live RAG stack also needs the configured model provider and Milvus.

Copy the relevant .env.example to .env locally when needed. Keep credentials outside Git. Run commands from the corresponding chapter directory.
