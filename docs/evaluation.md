# Evaluation

This guide describes the implemented benchmark and report workflow. Evaluation results are controlled experiments on a fixed dataset and local benchmark corpus; they are not production performance guarantees.

## Evaluation architecture

`scripts/run_rag_evaluation.py` loads the evaluation dataset and benchmark documents, constructs a `RAGPipeline` for `advanced_rag_benchmark`, and runs `AutomatedRAGEvaluator`. The evaluator records generated answers, retrieved sources and contexts, retrieval metrics, RAGAS metrics, latency, token-usage metadata, and per-metric status. `src/evaluation/resource_cleanup.py` centralizes cleanup of evaluator and pipeline resources.

`scripts/compare_retrieval_configurations.py` runs paired hybrid retrieval with reranking disabled and enabled for each dataset question. It alternates the order of the two modes across questions, warms the Cross-Encoder before measuring queries, and reports per-question and aggregate results.

```mermaid
flowchart LR
    DS[Evaluation dataset] --> EV[AutomatedRAGEvaluator]
    BQ[(advanced_rag_benchmark)] --> BV[Benchmark validation and document loading]
    BV --> RP[RAGPipeline]
    RP --> EV
    EV --> RM[Retrieval metrics]
    EV --> RG[RAGAS metrics via Gemini]
    EV --> STATUS[Metric status and failure summary]
    RM --> REPORT[Timestamped JSON and CSV]
    RG --> REPORT
    STATUS --> REPORT
    REPORT --> DASH[Evaluation Dashboard]
```

The Evaluation Dashboard also loads historical reports through `frontend/services/evaluation_report_service.py`. Loading a report does not create a Qdrant client or execute an evaluation. Dashboard execution is a separate, explicitly confirmed action.

The dataset loader requires at least `minimum_dataset_size` questions (20 by default), and rejects an invalid minimum configuration. Empty datasets retain a specific empty-dataset error.

## Dataset and collection isolation

The configured dataset is `data/evaluation/rag_evaluation_dataset.json`. The benchmark corpus manifest identifies ten external PDF inputs under `data/raw/benchmark_corpus/`; those files are not shipped as part of the repository. The evaluation dataset contains 20 questions in the current benchmark setup, with answerable and unanswerable questions and source labels for retrieval scoring.

Benchmark documents are read from `advanced_rag_benchmark`. Application uploads are stored in `advanced_rag_documents`. These are distinct collection names, and benchmark validation rejects other collection names. Both collections use the local storage directory configured in `configs/qdrant_config.py`; only one local Qdrant process may own that directory at a time. Stop Streamlit before running standalone benchmark preparation or evaluation commands. See [Operations](operations.md) for lock recovery and manual-script warnings.

## Prepare and run an evaluation

The four benchmark scripts have different prerequisites and effects:

| Script | Requirements and behavior |
|---|---|
| `scripts/verify_benchmark_corpus.py` | Offline. Requires the supplied benchmark PDFs and `data/evaluation/benchmark_corpus_manifest.json`. It verifies filenames and SHA-256 hashes; it does not access Qdrant or write files. |
| `scripts/prepare_benchmark_corpus.py` | Requires embedding-provider credentials and configuration, the supplied PDFs and manifest, and the evaluation dataset. It generates embeddings and updates the benchmark collection and generated mapping files as described below. |
| `scripts/run_rag_evaluation.py` | Requires Gemini/RAGAS provider configuration, the evaluation dataset, and a prepared `advanced_rag_benchmark` collection. It reads the collection and writes timestamped reports. |
| `scripts/compare_retrieval_configurations.py` | Requires embedding-provider configuration, a prepared `advanced_rag_benchmark` collection, and reranking enabled in configuration. Cross-Encoder weights may need to be downloaded. It reads the collection and writes timestamped reports. |

Supply the benchmark PDFs listed in `data/evaluation/benchmark_corpus_manifest.json`, then run the following from PowerShell at the repository root with Streamlit stopped:

```powershell
python scripts/verify_benchmark_corpus.py
python scripts/prepare_benchmark_corpus.py
python scripts/run_rag_evaluation.py
```

**Data replacement warning:** `scripts/prepare_benchmark_corpus.py` builds and validates a uniquely named staging collection, then promotes it to `advanced_rag_benchmark`. If that active benchmark collection already exists, promotion creates a backup, deletes the active collection, recreates it from the validated staging collection, and removes the backup after successful promotion. Recovery handling is provided for failures, but promotion is not atomic. Preparation also replaces `data/evaluation/source_chunk_mapping.json` and `data/evaluation/retrieval_ground_truth.json` using `os.replace`. Preserve independent backups of the existing benchmark collection and both generated JSON files before running preparation if their contents must be retained. The separate application collection, `advanced_rag_documents`, is not a promotion target and is not modified by this benchmark promotion.

To evaluate one question, pass its ID:

```powershell
python scripts/run_rag_evaluation.py --question-id Q01
```

To run the paired hybrid retrieval comparison:

```powershell
python scripts/compare_retrieval_configurations.py
```

Preparation, normal evaluation, and the retrieval comparison contact their configured embedding or Gemini/RAGAS providers as listed above; these requests need network access and may incur provider usage costs. Corpus verification is offline. The benchmark workloads are not required for browsing historical reports or running pytest.

## Retrieval metric definitions

Retrieved chunks are converted to unique source filenames, preserving their first appearance in the ranking. Metrics therefore score source documents rather than repeated chunks.

| Metric | Implementation |
|---|---|
| Precision@K | Relevant unique retrieved sources in the first K divided by the number of unique sources actually returned, up to K. If relevant labels exist but nothing is retrieved, the score is 0. |
| Recall@K | Relevant unique retrieved sources in the first K divided by the total number of relevant source labels. |
| Mean Reciprocal Rank (MRR) | Reciprocal rank of the first relevant unique retrieved source; 0 if none is retrieved. MRR considers the deduplicated ranking rather than truncating it at K. |

For a question with no relevant source labels, the metric functions return no score (`None`), rather than treating it as a retrieval failure. The evaluator also marks retrieval metrics unavailable for questions labelled unanswerable. Such questions are excluded from retrieval metric averages.

## RAGAS and answerability

The configured RAGAS metrics are faithfulness, answer relevancy, context precision, and context recall. Faithfulness and answer relevancy are attempted for both answerability groups when an answer is available. Context precision and context recall are attempted only for answerable questions because they require relevant reference material. Metrics may be unavailable when no answer or context exists, and individual metric exceptions are recorded as failures rather than silently presented as successful scores.

Each metric result has an explicit status (`success`, `disabled`, `unsupported`, `unavailable`, or `failure`). A successful calculation produces a value. Disabled means configuration excluded the calculation, so it was not run. Unsupported means the capability is not implemented, so it was not run; cost tracking is unsupported and no cost is estimated from token usage or provider pricing. Unavailable means the metric could not be calculated for that record, such as when required answer/context data is absent; it is not equivalent to a score of zero. Failure means an attempted calculation raised an execution error. These states are preserved in reports and are not substituted for successful numeric values.

RAGAS uses configured Gemini models and external provider calls. Results may vary with model/provider behavior and are not a substitute for human review.

## Latency

The normal RAG evaluator measures the duration of `RAGPipeline.ask`, which includes retrieval and answer generation; it does not include subsequent RAGAS scoring. The retrieval A/B script measures `HybridRetriever.search` per query, with one-time Cross-Encoder initialization and warmup excluded. These latency values measure different work and should not be compared as if they were the same metric. Machine load, network, model service, and cache state affect timings.

## Reports and dashboard

Normal evaluation writes timestamped JSON and CSV reports under `reports/evaluation/`, opening new files exclusively to avoid overwriting existing reports. The retrieval A/B script writes timestamped JSON and CSV files to the same directory. Reports include generated answers and retrieved context/source information; treat them as potentially sensitive application output.

The Evaluation Dashboard discovers and validates supported report formats, displays historical normal evaluations and retrieval A/B comparisons, and supports compatible legacy CSV reports. Malformed or partial report formats are reported in the listing; one valid format can remain usable when its paired format is invalid. Report browsing is separate from starting a new evaluation.

## Reproducibility and historical results

Evaluation results depend on the exact corpus PDFs, manifest checksums, dataset, model identifiers, package versions, provider behavior, and runtime environment. Preserve those inputs and the generated report when comparing runs. The fixed benchmark is small and does not establish production-scale quality, latency, or cost.

The earlier README included a numerical reranking A/B summary, but the tracked repository does not provide associated run metadata and matching report artifacts sufficient to independently establish its provenance. Those numbers are intentionally not repeated here. Historical tracked CSVs use legacy report formats and should not be treated as artifacts for that newer comparison.
