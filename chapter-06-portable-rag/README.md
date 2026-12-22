Chapter 6: PortableRAG

PortableRAG is a source-cited document question-answering starter kit. It is the companion project for Chapter 6, so this README is intentionally operational: setup, configuration, commands, troubleshooting, and file layout live here instead of in the chapter.

Default stack:

```text
OpenRouter API + local sentence-transformer embeddings + Milvus + FastAPI + Streamlit
```

The implementation is built around small interfaces so you can swap the LLM provider, embedding model, vector database, or framework without rewriting the whole pipeline.

## What This Project Builds

The project does four things:

1. Ingest Markdown, TXT, HTML, and PDF files.
2. Store chunks and citation metadata in Milvus.
3. Retrieve relevant chunks for a question.
4. Generate a grounded answer with source citations.

This is a production-minded prototype, not a production-grade system. It does not include enterprise access control, full observability, prompt-injection defense, high availability, hybrid search, reranking, or deep evaluation.

## Architecture

```text
User question
     |
     v
Embed question
     |
     v
Search vector store
     |
     v
Retrieved chunks
     |
     v
Build context block
     |
     v
Generate grounded answer
     |
     v
Answer + citations + retrieved evidence
```

## Full Repository Layout

```text
chapter-06-portable-rag/
  README.md
  .env.example
  .gitignore
  pyproject.toml
  requirements.txt
  docker-compose.yml
  src/
    rag_core/
      __init__.py
      config.py
      context.py
      factory.py
      ingestion.py
      interfaces.py
      models.py
      pipeline.py
      prompt.py
      providers/
        __init__.py
        openai_compatible.py
        sentence_transformers.py
      stores/
        __init__.py
        memory_store.py
        milvus_store.py
    rag_langchain/
      __init__.py
      chain.py
      ingest.py
    api/
      __init__.py
      main.py
    ui/
      __init__.py
      streamlit_app.py
  examples/
    manual_rag.py
    langchain_rag.py
    run_smoke_tests.py
    smoke_tests.json
    docs/
      benefits-faq.md
      remote-policy.md
      travel-policy.md
  tests/
    test_context.py
    test_ingestion.py
    test_pipeline.py
```

## Requirements

- Python 3.11 or newer.
- Docker Desktop or another Docker Compose compatible runtime for local Milvus.
- An OpenRouter API key, or another OpenAI-compatible model endpoint.
- Enough disk space for the sentence-transformer model download.

The tests for `rag_core` can run without Milvus or an API key.

## Setup With `pip`

Create an environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

PowerShell activation may be blocked by local execution policy. If activation fails, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then open a new terminal and activate again.

## Setup With `uv`

If you use `uv`, this is the equivalent path:

```bash
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install -e .
```

## Configuration

Copy the environment example:

```bash
copy .env.example .env
```

Full example:

```env
# LLM provider. Any OpenAI-compatible endpoint can work with this starter kit.
LLM_PROVIDER=openrouter
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=replace_me
LLM_MODEL=replace_with_openrouter_model_slug
LLM_TEMPERATURE=0
LLM_MAX_TOKENS=700

# Local embedding model used by default.
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5

# Vector store. Use "milvus" for the default project, or "memory" for quick tests.
VECTOR_STORE=milvus
MILVUS_URI=http://localhost:19530
COLLECTION_NAME=company_docs

# RAG behavior.
CHUNK_SIZE_TOKENS=300
CHUNK_OVERLAP_TOKENS=60
TOP_K=5
CONTEXT_TOKEN_BUDGET=1600

# Operational settings.
LOG_LEVEL=INFO
UPLOAD_DIR=data/uploads

# UI.
RAG_API_URL=http://localhost:8000
```

Use any OpenRouter model slug supported by your account. Do not commit real API keys.

## Provider Switching Matrix

OpenAI-compatible means the provider accepts requests shaped like the OpenAI Chat Completions API. In practice, switching providers usually means changing `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.

| Runtime | Base URL | Notes |
| --- | --- | --- |
| OpenRouter | `https://openrouter.ai/api/v1` | Default gateway for hosted models from multiple providers. |
| OpenAI | `https://api.openai.com/v1` | Use an OpenAI API key and model name. |
| Groq | `https://api.groq.com/openai/v1` | Fast hosted inference for supported models. |
| Together | `https://api.together.ai/v1` | Hosted open-model inference. |
| Ollama | `http://localhost:11434/v1` | Local runtime; may accept a placeholder API key. |
| LM Studio | `http://localhost:1234/v1` | Local runtime; start the local server first. |
| vLLM | `http://localhost:8000/v1` | Self-hosted OpenAI-compatible server. |

Compatibility is not perfect. Providers can differ in supported parameters, rate limits, model names, streaming behavior, token accounting, and error formats.

## Start Milvus

Start the default local Milvus stack:

```bash
docker compose up -d
```

Check containers:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs -f milvus
```

Stop services:

```bash
docker compose down
```

Delete local volumes when you want a clean index:

```bash
docker compose down
Remove-Item -Recurse -Force .\volumes
```

Milvus listens on:

```text
19530  client/API port
9091   health and metrics port
```

For quick tests without Milvus, use the in-memory store:

```env
VECTOR_STORE=memory
```

The memory store is not durable and is only meant for tests and small demos.

## Milvus Adapter Notes

The complete implementation is in `src/rag_core/stores/milvus_store.py`.

It handles:

- connecting to Milvus,
- creating the collection when missing,
- storing vectors and metadata,
- deleting stale chunk IDs before reinserting,
- searching by query vector,
- listing documents,
- listing chunks for one document,
- deleting all chunks for one document.

The adapter deliberately does not contain prompt logic, model calls, UI code, or answer formatting. Its job is storage and retrieval only.

## Parser Notes

The ingestion code is in `src/rag_core/ingestion.py`.

Supported files:

| Type | Behavior | Caveat |
| --- | --- | --- |
| Markdown | Extracts heading text as section metadata. | Nested heading paths are not fully modeled. |
| TXT | Reads UTF-8 text with replacement for invalid bytes. | No page or section metadata. |
| HTML | Removes scripts/styles and extracts visible text with BeautifulSoup. | Complex tables may lose structure. |
| PDF | Uses `pypdf` to extract page text. | Scanned PDFs may return empty text without OCR. |

Scanned PDFs, tables, spreadsheets, and image-heavy documents need stronger parsing. That is out of scope for Chapter 6.

## Run the Manual RAG Example

Ingest sample docs and ask a question:

```bash
python examples/manual_rag.py --ingest-samples --question "Can I work remotely from another country?"
```

Inspect retrieval without generating an answer:

```bash
python examples/manual_rag.py --ingest-samples --debug-only --question "What meals are reimbursed during travel?"
```

Expected behavior:

```text
Answer mentions HR and Legal approval for international remote work.
Sources include remote-policy.md.
```

## Run the API

Start FastAPI:

```bash
uvicorn api.main:app --reload
```

Health check:

```bash
curl http://localhost:8000/health
```

### API Reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check that the API process is running. |
| `POST` | `/ingest` | Upload and ingest one document. |
| `POST` | `/ask` | Ask a question over ingested documents. |
| `POST` | `/debug/retrieve` | Inspect retrieved chunks without answer generation. |
| `GET` | `/documents` | List document IDs in the vector store. |
| `GET` | `/chunks/{doc_id}` | List stored chunks for one document. |
| `DELETE` | `/documents/{doc_id}` | Delete all chunks for one document. |

### Upload A Document

```bash
curl -X POST http://localhost:8000/ingest ^
  -F "file=@examples/docs/remote-policy.md"
```

Response:

```json
{
  "doc_id": "remote-policy",
  "source": "remote-policy.md",
  "chunk_count": 2
}
```

### Ask A Question

```bash
curl -X POST http://localhost:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"Can employees work remotely from another country?\",\"top_k\":5}"
```

Response shape:

```json
{
  "answer": "Employees may work remotely from another country only with prior HR and Legal approval. [Source 1]",
  "answerable": true,
  "sources": [
    {
      "source_id": "Source 1",
      "file": "remote-policy.md",
      "page": null,
      "section": "International Remote Work",
      "chunk_id": "remote-policy:p000:c002"
    }
  ],
  "retrieved_chunks": []
}
```

### Debug Retrieval

```bash
curl -X POST http://localhost:8000/debug/retrieve ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What meals are reimbursed during travel?\",\"top_k\":5}"
```

Use this endpoint first when an answer is wrong.

### Common Status Codes

| Status | Meaning |
| --- | --- |
| `200` | Request succeeded. |
| `400` | Bad upload, unsupported content, or no chunks extracted. |
| `422` | Request JSON did not match the API schema. |
| `500` | Provider, vector-store, or unexpected server failure. |

## Run the Streamlit UI

In a second terminal:

```bash
streamlit run src/ui/streamlit_app.py
```

The UI supports:

- uploading Markdown, TXT, HTML, and PDF files,
- asking a question,
- setting `top_k`,
- reading the answer,
- inspecting source citations,
- expanding retrieved chunks.

If Streamlit cannot reach FastAPI, check `RAG_API_URL` and confirm `uvicorn` is running.

## Optional LangChain Version

The framework-free implementation is the primary teaching path. After that works, run the LangChain version to see how the same RAG stages map to framework components:

```bash
python examples/langchain_rag.py "Can I work remotely from another country?"
```

LangChain is a convenience layer here. It does not replace the RAG architecture.

## Smoke Tests

Run unit tests:

```bash
pytest
```

Run the RAG smoke cases:

```bash
python examples/run_smoke_tests.py --ingest-samples
```

These smoke cases call the configured LLM and vector store. For a cheaper local retrieval check, set `VECTOR_STORE=memory`; for a full default run, start Milvus and set a valid `LLM_API_KEY` and `LLM_MODEL`.

The smoke-test file includes five answerable questions and three unanswerable questions:

```json
[
  {
    "question": "Can employees work remotely from another country?",
    "expected_source": "remote-policy.md",
    "answerable": true
  },
  {
    "question": "What is the CEO's favorite movie?",
    "expected_source": null,
    "answerable": false
  }
]
```

See `examples/smoke_tests.json` for the full set.

The smoke runner checks:

- whether the expected source was returned for answerable questions,
- whether answerability matched the case,
- whether answerable cases returned sources,
- whether unanswerable cases refused.

These are not launch-quality evals. They are basic regression checks for the starter kit.

## Common Setup Problems

| Problem | Likely Cause | Fix |
| --- | --- | --- |
| `Connection refused` from Milvus | Docker services are not running or Milvus is still starting | Run `docker compose up -d`, then `docker compose logs -f milvus` |
| Wrong vector dimension | Collection was created with a different embedding model | Delete the collection or remove `volumes/` and reingest |
| Missing API key | `.env` is missing or not loaded | Copy `.env.example` to `.env` and set `LLM_API_KEY` |
| OpenRouter model not found | Bad model slug or account lacks access | Choose a model slug available in your OpenRouter account |
| Sentence Transformers download fails | Network, disk, or certificate issue | Retry, check disk space, or pre-download the model |
| PDF extraction returns empty text | PDF is scanned or image-only | Use OCR before ingestion |
| Streamlit cannot reach FastAPI | API is not running or `RAG_API_URL` is wrong | Start `uvicorn api.main:app --reload` and check `RAG_API_URL` |
| Docker volume contains stale collection | Old vectors remain after schema/model changes | Stop Docker and remove `volumes/`, then restart and reingest |
| Empty retrieval | No documents ingested or bad chunking | Run with `--ingest-samples` and inspect `/debug/retrieve` |
| Slow first run | Embedding model download or cold model provider | Wait for the first download and reuse the same environment |

## Packaging Readiness Checklist

- README explains setup and known limits.
- `.env.example` contains no real secrets.
- Sample documents are present.
- Smoke tests are present.
- Unit tests pass.
- Docker Compose starts Milvus locally.
- Provider switching is documented.
- Vector-store boundaries are documented.
- Parser caveats are documented.
- Troubleshooting notes cover common setup failures.

## Good Enough for Chapter 6

This project is good enough when:

- dense retrieval returns relevant chunks,
- context includes stable source labels,
- answer text cites those labels,
- unanswerable questions refuse instead of guessing,
- the debug endpoint shows the retrieved evidence.

The next chapter improves retrieval quality with hybrid search, filters, reranking, and retrieval tests.

## References

- OpenRouter Quickstart: https://openrouter.ai/docs/quickstart
- Groq OpenAI compatibility: https://console.groq.com/docs/openai
- Together OpenAI compatibility: https://docs.together.ai/docs/openai-api-compatibility
- Ollama OpenAI compatibility: https://github.com/ollama/ollama/blob/main/docs/openai.md
- LM Studio OpenAI compatibility: https://lmstudio.ai/docs/app/api/endpoints/openai
- vLLM OpenAI-compatible server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- LangChain RAG tutorial: https://docs.langchain.com/oss/python/langchain/rag
- Milvus RAG with LangChain: https://milvus.io/docs/integrate_with_langchain.md
- Milvus Lite: https://milvus.io/docs/milvus_lite.md
- LlamaIndex RAG overview: https://developers.llamaindex.ai/python/framework/understanding/rag/
- FastAPI file uploads: https://fastapi.tiangolo.com/tutorial/request-files/
- Streamlit file uploader: https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader
- Gao et al., "Retrieval-Augmented Generation for Large Language Models: A Survey": https://arxiv.org/abs/2312.10997
- Barnett et al., "Seven Failure Points When Engineering a Retrieval Augmented Generation System": https://doi.org/10.1145/3644815.3644945
