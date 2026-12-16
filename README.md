# Advanced RAG System

An application for indexing local documents and answering questions with retrieved, source-linked context. It combines Gemini embeddings and generation, local Qdrant vector storage, dense and BM25 retrieval, Reciprocal Rank Fusion (RRF), and optional Cross-Encoder reranking.

The Streamlit application includes a Dashboard, Document Library, AI Chat, and Evaluation Dashboard. There is no implemented HTTP API in this repository.

## Features

- Ingest PDF, DOCX, TXT, and Markdown files.
- Extract and clean text, split it into chunks, embed chunks, and store them in a local Qdrant collection.
- Group the persistent document inventory by file identity and detect duplicate uploads by file hash.
- Retrieve with dense search and BM25, combine rankings with RRF, and optionally rerank results with a Cross-Encoder.
- Generate answers with Gemini and validate citation labels against sources created from the retrieved context.
- Browse historical evaluation reports and run explicitly confirmed evaluations from the dashboard.

Uploads are limited to 25 MiB per file, 10 files per submission, and 100 MiB total per submission. Supported extensions are `.pdf`, `.docx`, `.txt`, and `.md`.

## Technology

| Area | Implementation |
|---|---|
| Application UI | Streamlit |
| Language models and embeddings | Google Gemini through the Google GenAI integrations |
| Vector storage | Local Qdrant |
| Keyword retrieval | BM25 (`rank-bm25`) |
| Hybrid ranking | Reciprocal Rank Fusion |
| Optional reranking | Sentence Transformers Cross-Encoder |
| Document processing | PyMuPDF and python-docx |
| Evaluation | Retrieval metrics and RAGAS |

## Architecture overview

`ApplicationService` coordinates upload validation, recovery, indexing, and the persistent document snapshot. `RAGPipeline` calls hybrid retrieval, constructs bounded context with an application-generated source map, generates an answer, and validates its citations. Reranking is optional and is off for ordinary chat requests unless enabled in the retrieval controls.

```mermaid
flowchart LR
    U[Streamlit UI] --> AS[ApplicationService]
    AS --> I[Extraction and cleaning]
    I --> C[Chunking]
    C --> E[Gemini embeddings]
    E --> VS[VectorStore / local Qdrant]
    AS --> RP[RAGPipeline]
    RP --> DR[DenseRetriever]
    RP --> BR[BM25Retriever]
    DR --> RRF[Reciprocal Rank Fusion]
    BR --> RRF
    RRF --> CR[ContextBuilder and source map]
    CR --> G[Gemini generation]
    G --> CM[CitationManager]
    CM --> UI[Answer and source references]
```

See [Architecture](docs/architecture.md) for the implemented component flow and lifecycle details.

## Quick start

The supported Python version is **3.13.x**. Validation was performed on **64-bit Windows** using Python 3.13.1. Other operating systems and processor architectures have not been validated and are not included in this support declaration.

In PowerShell:

```powershell
git clone https://github.com/Mintoxd/Advanced-RAG-System.git
Set-Location Advanced-RAG-System
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install development dependencies, including pytest:

```powershell
python -m pip install -r requirements-dev.txt
```

For runtime-only installation, use the production requirements:

```powershell
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure the required `GOOGLE_API_KEY` and `GEMINI_EMBEDDING_MODEL`. The template's starter embedding model is `gemini-embedding-2`. `GEMINI_MODEL` is optional and defaults to `gemini-3.5-flash-lite`. Never commit API keys. Then start the UI:

```powershell
streamlit run frontend/app.py
```

Open the local address printed by Streamlit. In **Document Library**, upload supported files and review their indexing status in the persisted inventory. In **AI Chat**, enter a question, set the result limit, and optionally enable reranking. The response displays verified source references separately from other retrieved sources.

For complete setup, storage-safety, manual-script, and evaluation instructions, see:

- [Operations and troubleshooting](docs/operations.md)
- [Evaluation workflow and metrics](docs/evaluation.md)

## Tests

Install `requirements-dev.txt`, activate the project virtual environment, then run the automated tests:

```powershell
python -m pytest
```

Pytest collects automated tests from `tests/` as configured by `pytest.ini`. The three public manual scripts in `scripts/` are separate from pytest: `test_evaluation_dataset.py` validates the shipped evaluation dataset, `test_ingestion.py` demonstrates supported document loaders using temporary fixtures, and `test_ingestion_scale.py` exercises ingestion with a generated temporary corpus. Run them from the project root with the development dependencies installed. See [Operations](docs/operations.md) for details.

## Project structure

```text
configs/       Application, Qdrant, model, retrieval, and evaluation settings
data/          Local uploads, recovery state, evaluation inputs, and test documents
docs/          Architecture, operations, and evaluation guides
frontend/      Streamlit app, UI components, and application/report services
reports/       Historical and generated evaluation reports
scripts/       Benchmark commands and the three documented manual demonstrations
src/chunking/  Chunking strategies and metadata
src/embeddings/Embedding generation and Qdrant VectorStore
src/evaluation/Datasets, metrics, benchmark validation, and evaluation runners
src/generation/RAG pipeline, context, generation, and citation validation
src/ingestion/ Document extraction, cleaning, metadata, and duplicate detection
src/reranking/ Optional Cross-Encoder reranker
src/retrieval/ Dense, BM25, hybrid retrieval, and RRF
tests/         Automated pytest suite
```

## Known limitations

- Local Qdrant storage permits only one process to hold a given storage directory at a time. The application and benchmark use separate collections in the same configured storage directory, so standalone benchmark commands must run with Streamlit stopped.
- Gemini embedding, answer-generation, and RAGAS evaluation requests require network access and may incur provider usage costs.
- Evaluation scores and latency come from a fixed benchmark setup; they are not production performance guarantees.
- Prompt-injection instructions treat retrieved text as untrusted reference data but are not a complete security boundary.
- Process shutdown cleanup is best effort. Forced termination may prevent cleanup callbacks from running.
