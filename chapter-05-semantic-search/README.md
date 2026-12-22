Chapter 05 Semantic Search

Local semantic search workbench for Chapter 5 of *LLM Engineering in Action*.

This project turns the chapter into a runnable retrieval pipeline:

- chunks local Markdown documents
- generates normalized embeddings with `sentence-transformers/all-MiniLM-L6-v2`
- stores chunks, vectors, and metadata in a persistent FAISS index plus a local metadata file
- runs semantic search queries
- evaluates retrieval with `Hit Rate@3` and `MRR`

FAISS is used here as a library, not a database. That is deliberate for Chapter 5: it keeps the retrieval mechanics visible. It also means metadata storage, filtering, updates, and multi-tenant safety are your responsibility if you keep this architecture in production.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

## Configuration

Default `.env` settings:

```text
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
FAISS_STORE_DIR=faiss_store
INDEX_NAME=support_docs
CORPUS_DIR=sample_corpus
EVAL_FILE=eval_queries.json
CHUNK_SIZE=40
CHUNK_OVERLAP=10
```

No API key is required. The model downloads locally on first run.

## Run

Ingest the sample corpus:

```bash
python semantic_search.py ingest
```

Search:

```bash
python semantic_search.py search "Can I get my money back after buying?"
```

Evaluate retrieval:

```bash
python semantic_search.py evaluate
```

## Expected Behavior

After ingestion, the FAISS index and metadata persist to `faiss_store/`.

Search results print:

- source filename
- chunk index
- similarity score
- retrieved text

Evaluation prints each query with its matches, followed by:

- `Hit Rate@3`
- `MRR`

## Project Structure

```text
chapter-05-semantic-search/
|-- semantic_search.py
|-- sample_corpus/
|   |-- refund_policy.md
|   |-- upload_help.md
|   |-- account_security.md
|   |-- enterprise_billing.md
|   `-- integrations.md
|-- eval_queries.json
|-- requirements.txt
|-- .env.example
|-- .gitignore
`-- README.md
```

## Troubleshooting

If PowerShell blocks virtual environment activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If the first run is slow, that is usually the model download.

If search quality is poor, inspect:

- chunk size and overlap
- source document quality
- whether the expected file was ingested at all
- whether evaluation queries are too vague for the small local model

If you want cosine-style ranking, keep the vectors normalized. This project uses `IndexFlatIP`, so higher scores are better.
