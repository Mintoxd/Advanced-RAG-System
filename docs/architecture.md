# Architecture

This guide describes the implemented local Streamlit application and RAG pipeline. The repository does not include an HTTP API.

## System overview

```mermaid
flowchart TD
    UI[Streamlit: Dashboard / Document Library / AI Chat / Evaluation] --> AS[ApplicationService]
    AS --> REC[Recovery journal and upload validation]
    AS --> ING[IngestionPipeline]
    ING --> EX[PDF / DOCX / TXT / Markdown extraction]
    EX --> CLEAN[Text cleaning and document metadata]
    CLEAN --> CH[ChunkingPipeline]
    CH --> EMB[EmbeddingPipeline and EmbeddingEngine]
    EMB --> VS[VectorStore]
    VS --> AQ[(Local Qdrant: advanced_rag_documents)]

    AS --> RP[RAGPipeline]
    RP --> HR[HybridRetriever]
    HR --> D[DenseRetriever]
    D --> VS
    HR --> B[BM25Retriever over document snapshot]
    D --> RRF[ReciprocalRankFusion]
    B --> RRF
    RRF --> RR[Optional Cross-Encoder reranking]
    RR --> CB[ContextBuilder]
    CB --> GE[GenerationEngine / Gemini]
    GE --> CM[CitationManager]
    CM --> UI

    EVAL[Evaluation runners and report service] --> BQ[(Local Qdrant: advanced_rag_benchmark)]
    EVAL --> REPORTS[reports/evaluation]
    UI --> REPORTS
```

The application and benchmark collections have distinct names, but local Qdrant uses the same storage directory from `configs/qdrant_config.py`. Its local storage lock means a single process may own that directory at a time.

## Document upload and indexing

1. The Document Library sends uploaded files to `ApplicationService` in `frontend/services/application_service.py`.
2. The service validates the batch’s file names, extensions, file sizes, aggregate size, and count before reading file contents. It stages files below the configured upload directory and uses a recovery journal under `data/application/`.
3. `IngestionPipeline` in `src/ingestion/pipeline.py` calculates a file hash, checks for duplicates, extracts text through `src/ingestion/loaders.py`, cleans it, and enriches its metadata. PDF extraction records page numbers; DOCX, TXT, and Markdown loaders provide document-level text.
4. `ChunkingPipeline` in `src/chunking/pipeline.py` applies the application-configured `recursive` strategy and adds chunk metadata.
5. `EmbeddingPipeline` and `EmbeddingEngine` in `src/embeddings/` generate configured 3072-dimensional Gemini embeddings and pass chunks to `VectorStore`.
6. `VectorStore` in `src/embeddings/vector_store.py` stores points in `advanced_rag_documents`. Persisted records are read back into the service snapshot; inventory groups chunks using file hash or document identity and does not merge documents by filename alone.

The configured formats are `.pdf`, `.docx`, `.txt`, and `.md`. Limits are 25 MiB per file, 10 files per submission, and 100 MiB for the entire submission.

## ApplicationService and RAGPipeline

`ApplicationService` owns application initialization, recovery, uploads, the in-memory document snapshot, and the active RAG pipeline. It opens a temporary `VectorStore` to read persisted records and closes that client. When there are documents, it creates a `RAGPipeline`, whose retriever owns the persistent Qdrant client used for dense search.

`RAGPipeline` in `src/generation/rag_pipeline.py` coordinates these stages for each question:

1. Call `HybridRetriever.search` with the question, result limit, optional metadata filter, and rerank flag.
2. Pass retrieved chunks to `ContextBuilder`.
3. Generate an answer with `GenerationEngine`.
4. Validate citation labels with `CitationManager`.
5. Return the answer, verified citations, retrieved sources, contexts, chunk details, and usage metadata to the UI.

If no usable context is returned, the pipeline uses a no-sufficient-information response rather than asking Gemini to answer without context.

## Retrieval and reranking

- `DenseRetriever` in `src/retrieval/dense_retriever.py` uses the Qdrant VectorStore and the embedding engine to find semantically similar chunks.
- `BM25Retriever` in `src/retrieval/bm25_retriever.py` performs keyword retrieval over the loaded document snapshot.
- `HybridRetriever` in `src/retrieval/hybrid_retriever.py` applies compatible metadata filtering, obtains results from both retrievers, and combines rankings with `ReciprocalRankFusion` in `src/retrieval/rrf.py`.
- `CrossEncoderReranker` in `src/reranking/reranker.py` can rerank candidates. Ordinary chat requests default to reranking off; the UI exposes an opt-in control. The configured candidate and final limits are in `configs/reranking_config.py`.

The usual hybrid result limit is five; the chat control permits a candidate limit up to ten. Exact behavior is controlled by the retrieval and reranking configuration files.

## Context, generation, and citations

`ContextBuilder` in `src/generation/context_builder.py` selects up to five chunks and enforces a 20,000-character context limit. It serializes retrieved text as JSON reference data and labels sources from application metadata. Stable `document_id` is preferred; a strict SHA-256 file hash supports legacy identity. Retrieved text is treated as untrusted input and cannot supply citation mappings.

`GenerationEngine` in `src/generation/generation_engine.py` calls the configured Gemini model synchronously through `invoke()`. Streaming generation is not supported or configurable. Source labels are added to the retrieved context by `ContextBuilder`; `RAGPipeline` validates generated citations against that source map and returns verified references separately from other retrieved sources. The generation configuration controls model sampling and output limits, while context size is configured by `max_context_chunks` and `max_context_characters`.

`CitationManager` in `src/generation/citation_manager.py` checks generated `[S<number>]` citations against the source map created for that answer. Valid citations are returned as verified sources. Unknown or malformed citation references are marked as unverified and omitted from the verified source list. The UI presents verified references separately from retrieved sources.

## Evaluation components

Evaluation is implemented under `src/evaluation/` and `scripts/`:

- `dataset_loader.py` reads the configured evaluation dataset.
- `benchmark_validation.py` reads only `advanced_rag_benchmark` and validates its source inventory.
- `automated_evaluator.py` runs RAG questions, retrieval metrics, RAGAS metrics, and status tracking.
- `retrieval_metrics.py` calculates Precision@K, Recall@K, and MRR.
- `evaluation_status.py` records `success`, `disabled`, `unsupported`, `unavailable`, and `failure` metric statuses. Disabled and unsupported metrics are not executed; unavailable values are not zero scores, and failures indicate attempted calculations that raised errors. Cost tracking is unsupported and no cost is inferred. The dataset loader enforces the configured minimum dataset size (20 questions by default).
- `benchmark_collection_lifecycle.py` validates staging and promotes benchmark data with recovery handling.
- `frontend/services/evaluation_report_service.py` validates and loads saved report files without constructing Qdrant clients.
- `frontend/components/evaluation_dashboard.py` presents history and provides separately confirmed evaluation actions.

The benchmark collection name is `advanced_rag_benchmark`; the application collection is `advanced_rag_documents`. See [Evaluation](evaluation.md) for metric definitions, report handling, and limitations.

## Streamlit and Qdrant lifecycle

`frontend/app.py` caches one `ApplicationService` resource with `st.cache_resource`. A release callback calls `close()`. Failed cleanup is retained in a process-local pending registry and retried before a replacement service is created. A registered `atexit` callback also attempts cleanup. Shutdown cleanup is best effort and is not guaranteed after forced termination.

The service and its lower-level pipeline/retriever/store close methods delegate cleanup to the owned resources. A close failure retains the pipeline reference for retry. Local Qdrant storage must not be opened by two processes at once. Stop the application before running standalone benchmark commands that use the same storage directory; do not manipulate Qdrant lock files. See [Operations](operations.md) for recovery steps.
