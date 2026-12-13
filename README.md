# Advanced RAG System

An end-to-end Retrieval-Augmented Generation (RAG) system designed to retrieve relevant information from large document collections and generate accurate, context-grounded responses using Google's Gemini models.

The system combines intelligent document ingestion, multiple chunking strategies, vector search, keyword-based retrieval, and hybrid search with Reciprocal Rank Fusion (RRF). Hybrid retrieval is the default; Cross-Encoder reranking is available as an optional feature.

## Key Features

### 1. Document Ingestion
- Supports PDF, DOCX, TXT, and Markdown.
- Automated text extraction and cleaning.
- Metadata extraction and document identification.
- Duplicate document detection.
- Batch directory processing with error isolation.

### 2. Intelligent Chunking
- Fixed-size chunking.
- Recursive character chunking.
- Semantic chunking.
- Chunk metadata enrichment.
- Configurable chunk sizes and overlap.

### 3. Embeddings and Vector Storage
- Google Gemini embeddings.
- 3072-dimensional embedding vectors.
- Persistent local vector storage using Qdrant.
- Batch embedding generation.
- Cosine similarity search.

### 4. Advanced Retrieval
- Dense vector retrieval.
- Sparse keyword retrieval using BM25.
- Hybrid retrieval combining dense and sparse search.
- Reciprocal Rank Fusion (RRF).
- Metadata-based filtering.

### 5. Cross-Encoder Reranking
- Relevance scoring using Sentence Transformers.
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Reranks retrieved candidates based on query-document relevance.
- Configurable candidate and final result limits.
- Optional reranking can be enabled per request with `rerank=True`; it is disabled by default.

### 6. Retrieval Evaluation
- Precision@K.
- Recall@K.
- Mean Reciprocal Rank (MRR).
- Retrieval latency measurement.
- CSV-based evaluation reports.

## Architecture

```text
              DOCUMENT COLLECTION
                      |
                      v
              DOCUMENT INGESTION
                      |
             Text Extraction
                      |
                Text Cleaning
                      |
              Metadata Extraction
                      |
                      v
              INTELLIGENT CHUNKING
                      |
          +-----------+-----------+
          |           |           |
         Fixed    Recursive    Semantic
          |           |           |
          +-----------+-----------+
                      |
                      v
                GEMINI EMBEDDINGS
                      |
                      v
                 QDRANT STORAGE
                      |
                      v
                 USER QUERY
                      |
             +--------+--------+
             |                 |
             v                 v
        DENSE SEARCH       BM25 SEARCH
             |                 |
             +--------+--------+
                      |
                      v
             RECIPROCAL RANK FUSION
                      |
                      v
               OPTIONAL CROSS-ENCODER
                 RERANKING
                      |
                      v
             TOP RELEVANT CHUNKS
                      |
                      v
               GEMINI GENERATION
                      |
                      v
              GROUNDED RESPONSE
```

*RAG generation and evaluation are implemented. API and frontend components remain planned.*

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Google Gemini |
| Embeddings | Gemini Embeddings |
| Framework | LangChain |
| Vector Database | Qdrant |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | Sentence Transformers |
| Document Processing | PyMuPDF, python-docx |
| Evaluation | Precision@K, Recall@K, MRR |
| Version Control | Git, GitHub |

## Project Structure

```text
Advanced-RAG-System/
│
├── configs/
│   ├── chunking_config.py
│   ├── embedding_config.py
│   ├── qdrant_config.py
│   ├── retrieval_config.py
│   └── reranking_config.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── evaluation/
│
├── notebooks/
│
├── reports/
│   └── evaluation/
│
├── scripts/
│
├── src/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── reranking/
│   ├── generation/
│   ├── evaluation/
│   └── api/
│
├── frontend/
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Retrieval Evaluation

The default retrieval path uses dense vector search and BM25, combines their rankings with Reciprocal Rank Fusion (RRF), and returns the top five results. Cross-Encoder reranking is optional and can be enabled on an individual request with `rerank=True`.

Retrieval metrics operate on unique source filenames, not individual chunks. Repeated chunks from one file count as one source, preserving the first occurrence in the ranking. Precision@5 is the number of relevant filenames among the first five unique retrieved filenames divided by the number of unique filenames actually returned (up to five); if no filenames are retrieved while relevant labels exist, it is zero. Recall@5 is the number of relevant filenames among those retrieved divided by the total number of relevant filenames. MRR is the reciprocal rank of the first relevant filename; it is zero when no relevant filename is retrieved. Questions with no relevant source labels are excluded from retrieval metric averages. The benchmark metrics below average the 17 answerable questions; the three unanswerable questions are excluded.

A controlled A/B comparison ran all 20 questions through hybrid retrieval with reranking off and on, using the same dataset labels and metric functions in both arms. Latency averages cover all 20 questions and exclude one-time Cross-Encoder model initialization. Per-question improvement or regression is classified by the sign of the equal-weight sum of the changes in Precision@5, Recall@5, and MRR.

| Metric | Hybrid (default, no reranking) | Hybrid + Cross-Encoder reranking |
|---|---:|---:|
| Average Precision@5 | 0.5784 | 0.6225 |
| Average Recall@5 | 0.7059 | 0.6373 |
| Average MRR | 0.8676 | 0.7843 |
| Average retrieval latency | 0.504 s | 0.674 s |

Reranking raised average Precision@5 by 0.0441, while lowering Recall@5 by 0.0686 and MRR by 0.0833. It also increased average latency by 0.170 seconds (about 34%). It improved the combined retrieval metrics for five answerable questions, worsened them for six, and left six unchanged. For Q01, reranking removed the only relevant source from the final top five. Based on this benchmark, hybrid retrieval without reranking is the default; reranking remains available for requests where its precision trade-off is desired.

These results are from a controlled benchmark run, not a production-scale evaluation. Latency varies with the machine and network. Earlier retrieval CSVs remain available at:

`reports/evaluation/retrieval_evaluation.csv`

`reports/evaluation/reranking_evaluation.csv`

### Reproduce the evaluation

Install runtime dependencies with `python -m pip install -r requirements.txt`. For development and tests, install `python -m pip install -r requirements-dev.txt`; this includes pytest. Run these commands after activating the project `.venv`, or invoke its interpreter directly (for example, `\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` in Windows PowerShell) to ensure the packages go into the project environment. The evaluation pipeline uses the packages pinned in `requirements.txt`, including LangChain, Gemini integrations, Qdrant, BM25, Sentence Transformers, RAGAS, and pandas. Corpus preparation also uses PyMuPDF and python-docx.

Set `GOOGLE_API_KEY` in a local `.env` file (see `.env.example`). Do not commit the key. The ten benchmark PDFs are external inputs and must be obtained separately; they are intentionally excluded from Git. Their filenames, titles, authors, source links, publication identifiers, and SHA-256 checksums are recorded in [`data/evaluation/benchmark_corpus_manifest.json`](data/evaluation/benchmark_corpus_manifest.json). Download the papers from their listed arXiv sources and the Qdrant documents from their listed Qdrant documentation pages. Save the PDFs under `data/raw/benchmark_corpus/` using the exact manifest filenames. Documentation pages may change; the manifest checksums identify the precise copies used for this benchmark. Verify the supplied files before preparation with:

```bash
python scripts/verify_benchmark_corpus.py
```

The command reports missing files or checksum mismatches and exits unsuccessfully if verification fails.

**Warning:** benchmark preparation recreates the local `advanced_rag_benchmark` Qdrant collection. It deletes the existing collection and all of its contents before ingesting the benchmark corpus. Back up anything important in that collection before running the command.

Prepare the benchmark collection with:

```bash
python scripts/prepare_benchmark_corpus.py
```

Run the normal 20-question RAG evaluation with:

```bash
python scripts/run_rag_evaluation.py
```

Run the paired hybrid retrieval A/B benchmark with:

```bash
python scripts/compare_retrieval_configurations.py
```

Both commands write timestamped files under `reports/evaluation/`; the normal evaluation runner creates report files exclusively and will not overwrite an existing report. Latency measurements vary by machine and network. The benchmark PDFs and local Qdrant storage are external or generated local state; do not commit them.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mintoxd/Advanced-RAG-System.git
cd Advanced-RAG-System
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

For tests and development tools, install the development dependencies into the activated `.venv` as well:

```bash
python -m pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

Never commit your actual API key to GitHub.

### 5. Prepare external benchmark PDFs

Follow the manifest and verification instructions in [Reproduce the evaluation](#reproduce-the-evaluation). The ten benchmark PDFs are not stored in this repository and must be supplied separately before preparing or evaluating the benchmark collection.

### 6. Run tests

Individual implementation and evaluation scripts are available in the `scripts/` directory.

For example:

```bash
python scripts/test_ingestion.py
python scripts/test_chunking_pipeline.py
python scripts/test_embedding_pipeline.py
python scripts/test_hybrid_retriever.py
python scripts/test_reranking_pipeline.py
```

## Development Roadmap

| Phase | Component | Status |
|---|---|---|
| 1 | Foundation and Architecture | Complete |
| 2 | Document Ingestion | Complete |
| 3 | Intelligent Chunking | Complete |
| 4 | Embeddings and Vector Storage | Complete |
| 5 | Advanced Retrieval | Complete |
| 6 | Cross-Encoder Reranking | Complete |
| 7 | RAG Generation | Complete |
| 8 | Evaluation and Optimization | Complete |
| 9 | API and Frontend | Planned |

## Author

**Subodh Donglikar**

B.Tech in Artificial Intelligence and Data Science

GitHub: [@Mintoxd](https://github.com/Mintoxd)
