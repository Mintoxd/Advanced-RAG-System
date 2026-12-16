# Setup and operations

Commands below are for Windows PowerShell and should be run from the project root unless stated otherwise. The supported Python version is **3.13.x**, validated on **64-bit Windows** with Python 3.13.1. Other platforms have not been validated and are outside this support declaration.

## Install and configure

```powershell
git clone https://github.com/Mintoxd/Advanced-RAG-System.git
Set-Location Advanced-RAG-System
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes `requirements.txt` and pytest. If PowerShell blocks virtual-environment activation under its execution policy, use the organization-approved policy or invoke the environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

For a runtime-only installation, install `requirements.txt` instead:

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` from the template and edit it in a trusted editor:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set these variable names locally; this guide intentionally does not contain `.env` values:

| Variable | Requirement | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | Required when initializing Gemini providers | Authenticates Gemini embedding and generation requests. |
| `GEMINI_EMBEDDING_MODEL` | Required for embedding initialization | Selects the embedding model. |
| `GEMINI_MODEL` | Optional | Selects the generation model; the configured default is `gemini-3.5-flash-lite`. |

Do not commit `.env` or paste API keys into shared documentation, logs, or shell history.

The starter value in `.env.example` for `GEMINI_EMBEDDING_MODEL` is `gemini-embedding-2`. The application expects **3072-dimensional** vectors. Keep the embedding model consistent with the model used to index existing documents. Matching vector dimensions do not imply that embeddings from different models share a compatible vector space. Changing the embedding model requires re-embedding documents into a replacement collection before switching application retrieval to it; do not mix vectors from different embedding models in one active collection.

## Start the application

From the activated environment and project root:

```powershell
streamlit run frontend/app.py
```

Open the local URL printed by Streamlit. The app provides four navigation pages:

### Dashboard

Shows application collection and snapshot statistics when the document service is ready.

### Document Library

Upload PDF, DOCX, TXT, or Markdown files. Limits are 25 MiB per file, 10 files per submission, and 100 MiB total per submission. The service checks a complete batch before reading file contents or beginning indexing. Existing file hashes are used for duplicate detection. The persistent inventory groups chunks by file identity, so a multi-chunk document appears as one row with its chunk count; identical filenames with different identities remain separate.

### AI Chat

Enter a question about indexed documents. The result limit defaults to five and can be adjusted up to ten. Cross-Encoder reranking is off by default and can be enabled per request in Retrieval settings. The answer shows verified citation references separately from other retrieved sources. Citation labels are checked against the source map built from the retrieved context.

### Evaluation

Browse historical JSON and CSV reports from `reports/evaluation`. Evaluation actions require explicit confirmation. The dashboard coordinates benchmark use through the application service lifecycle. For standalone evaluation scripts, follow the process restriction below.

## Application and benchmark storage safety

The collection names are fixed:

| Purpose | Collection |
|---|---|
| Uploaded application documents | `advanced_rag_documents` |
| Evaluation benchmark corpus | `advanced_rag_benchmark` |

Both collections use the local storage path in `configs/qdrant_config.py` (under the project’s `data` directory by default). Separate collection names do not allow concurrent local Qdrant clients: **only one process may hold that local storage at a time**.

Before running a standalone benchmark preparation or evaluation command, stop the Streamlit process normally. Do not start another Streamlit process or another local Qdrant client against that storage until the previous process has exited. Never delete, rename, or edit Qdrant lock files.

### Recover from a Qdrant storage lock conflict

1. Close the other Streamlit window or terminal that may be using this project’s local Qdrant storage.
2. If a standalone preparation/evaluation command is running, let it finish or stop it normally and wait for the process to exit.
3. Retry the intended operation with only one process using the storage directory.
4. If no process should be using it, investigate running project processes and shut down the owning process normally. Do not remove lock files as a recovery method.

The application reports a specific message when it recognizes Qdrant’s local-client lock conflict. Other initialization failures use a generic storage/service error. Cache-release and process-shutdown cleanup are best effort; a forced process termination can bypass cleanup.

## Benchmark commands

Run these from the project root, with Streamlit stopped:

```powershell
python scripts/verify_benchmark_corpus.py
python scripts/prepare_benchmark_corpus.py
python scripts/run_rag_evaluation.py
python scripts/compare_retrieval_configurations.py
```

The scripts have different service requirements: `verify_benchmark_corpus.py` is offline and only checks the supplied PDFs against the manifest; it does not access Qdrant. `prepare_benchmark_corpus.py` requires embedding-provider credentials and configuration. `run_rag_evaluation.py` requires Gemini/RAGAS configuration and a prepared `advanced_rag_benchmark` collection. `compare_retrieval_configurations.py` requires embedding-provider configuration, a prepared benchmark collection, reranking enabled in configuration, and may download Cross-Encoder weights. Evaluation calls may require network access and incur provider usage costs. These are workload commands, not part of the automated test suite.

**Back up benchmark data before preparation.** `prepare_benchmark_corpus.py` promotes a validated staging collection to `advanced_rag_benchmark`; when that collection exists, it is backed up, deleted, and recreated, and the backup is removed after successful promotion. Preparation also replaces `data/evaluation/source_chunk_mapping.json` and `data/evaluation/retrieval_ground_truth.json` using `os.replace`. Preserve independent copies of the existing collection and generated files if they need to be retained. The application collection `advanced_rag_documents` is separate and is not the target of benchmark promotion. See [Evaluation](evaluation.md) for the full workflow and per-script details.

## Automated tests

Install the development requirements, activate `.venv`, and run from the project root:

```powershell
python -m pytest
```

`pytest.ini` restricts collection to `tests/`. Automated tests use mocks and temporary paths for Qdrant lifecycle and end-to-end tests; they do not require the populated application or benchmark collections. This suite does not perform a live Gemini integration run or a benchmark evaluation.

## Manual scripts

Manual scripts are standalone demonstrations, separate from the automated pytest suite. Pytest collects from `tests/` only. The public manual script inventory is:

| Script | Purpose and data handling |
|---|---|
| `scripts/test_evaluation_dataset.py` | Validates the shipped evaluation dataset and its required fields and labels. Reads the repository dataset; does not call a provider or access Qdrant. |
| `scripts/test_ingestion.py` | Demonstrates PDF, DOCX, TXT, and Markdown loading with fixtures created in a temporary directory. |
| `scripts/test_ingestion_scale.py` | Exercises ingestion with generated text, duplicate, and corrupt-file fixtures in a temporary directory. |

Run a script from the project root with the development dependencies installed. The two ingestion demonstrations create their sample files only in temporary directories. These scripts are not substitutes for the automated tests; run the suite with `python -m pytest`.
