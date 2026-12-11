# Advanced RAG System

An end-to-end Retrieval-Augmented Generation (RAG) system designed to retrieve relevant information from large document collections and generate accurate, context-grounded responses using Google's Gemini models.

The system combines intelligent document ingestion, multiple chunking strategies, vector search, keyword-based retrieval, hybrid search, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.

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
- Optional reranking to balance relevance and latency.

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
               CROSS-ENCODER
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

*The generation, API, and frontend components are planned for subsequent development.*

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

A controlled evaluation was conducted using four manually labelled queries to compare hybrid retrieval against hybrid retrieval with Cross-Encoder reranking.

| Metric | Hybrid | Hybrid + Reranking |
|---|---:|---:|
| Average Precision@5 | 0.25 | 0.25 |
| Average Recall@5 | 1.00 | 1.00 |
| Average MRR | 1.00 | 1.00 |
| Average Latency | 678.22 ms | 1377.00 ms |

### Observations

- Both retrieval approaches successfully retrieved all labelled relevant documents.
- The first relevant result was ranked first across all four queries.
- Reranking did not improve the measured retrieval metrics on this particular dataset.
- Reranking increased average latency, partly due to model initialization during the first invocation.

Evaluation results are available in:

`reports/evaluation/retrieval_evaluation.csv`

`reports/evaluation/reranking_evaluation.csv`

These results represent controlled tests, not production-scale benchmarks.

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

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-2
```

Never commit your actual API key to GitHub.

### 5. Run tests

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
| 7 | RAG Generation | Planned |
| 8 | Evaluation and Optimization | Planned |
| 9 | API and Frontend | Planned |

## Author

**Subodh Donglikar**

B.Tech in Artificial Intelligence and Data Science

GitHub: [@Mintoxd](https://github.com/Mintoxd)