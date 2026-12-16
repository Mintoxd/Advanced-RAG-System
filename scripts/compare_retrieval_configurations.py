import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.evaluation_config import EVALUATION_CONFIG
from configs.reranking_config import RERANKING_CONFIG
from src.evaluation.benchmark_validation import load_benchmark_documents
from src.evaluation.dataset_loader import EvaluationDatasetLoader
from src.evaluation.retrieval_metrics import evaluate_retrieval
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.hybrid_retriever import HybridRetriever
from src.evaluation.resource_cleanup import close_resources, raise_with_cleanup


COLLECTION_NAME = "advanced_rag_benchmark"
METRIC_NAMES = ("precision@5", "recall@5", "mrr")


def extract_retrieved_sources(results):
    filenames = []
    for result in results:
        filename = (result.get("metadata") or {}).get("filename")
        if filename and filename not in filenames:
            filenames.append(filename)
    return filenames


def aggregate_configuration(rows):
    answerable_rows = [row for row in rows if row["answerable"]]
    return {
        "answerable_questions": len(answerable_rows),
        "precision@5": sum(
            row["metrics"]["precision@5"] for row in answerable_rows
        ) / len(answerable_rows),
        "recall@5": sum(
            row["metrics"]["recall@5"] for row in answerable_rows
        ) / len(answerable_rows),
        "mrr": sum(
            row["metrics"]["mrr"] for row in answerable_rows
        ) / len(answerable_rows),
        "average_latency_seconds": sum(
            row["latency_seconds"] for row in rows
        ) / len(rows)
    }


def classify_comparison(without_reranking, with_reranking):
    if not without_reranking["answerable"]:
        return {
            "classification": "not_scored",
            "metric_delta_sum": None,
            "relevant_sources_removed": []
        }

    metric_delta_sum = sum(
        with_reranking["metrics"][metric]
        - without_reranking["metrics"][metric]
        for metric in METRIC_NAMES
    )

    if metric_delta_sum > 1e-12:
        classification = "improved"
    elif metric_delta_sum < -1e-12:
        classification = "worsened"
    else:
        classification = "unchanged"

    removed_sources = [
        source for source in without_reranking["relevant_sources"]
        if source in without_reranking["retrieved_sources"]
        and source not in with_reranking["retrieved_sources"]
    ]

    return {
        "classification": classification,
        "metric_delta_sum": metric_delta_sum,
        "relevant_sources_removed": removed_sources
    }


def retrieve_configuration(retriever, record, rerank):
    started = time.perf_counter()
    results = retriever.search(
        query=record["question"],
        limit=5,
        rerank=rerank
    )
    latency = time.perf_counter() - started
    retrieved_sources = extract_retrieved_sources(results)

    if record["answerable"]:
        metrics = evaluate_retrieval(
            retrieved_ids=retrieved_sources,
            relevant_ids=record["relevant_sources"],
            k=5
        )
    else:
        metrics = {metric: None for metric in METRIC_NAMES}

    return {
        "question_id": record["question_id"],
        "question": record["question"],
        "answerable": record["answerable"],
        "relevant_sources": record["relevant_sources"],
        "retrieved_sources": retrieved_sources,
        "retrieved_chunks": [
            {
                "filename": (result.get("metadata") or {}).get("filename"),
                "chunk_id": result.get("id"),
                "score": result.get("score"),
                "rerank_score": result.get("rerank_score")
            }
            for result in results
        ],
        "metrics": metrics,
        "latency_seconds": latency
    }


def build_comparison(records, retriever):
    if not RERANKING_CONFIG["enabled"]:
        raise RuntimeError(
            "Configuration B requires reranking to be enabled in config."
        )

    # Exclude one-time model loading and warmup from per-query latency.
    retriever.reranker = CrossEncoderReranker()
    retriever.reranker.rerank(
        "benchmark warmup",
        [{"content": "warmup document"}],
        top_k=1
    )

    paired_results = []
    for index, record in enumerate(records):
        modes = (False, True) if index % 2 == 0 else (True, False)
        results_by_mode = {
            mode: retrieve_configuration(retriever, record, mode)
            for mode in modes
        }
        without_reranking = results_by_mode[False]
        with_reranking = results_by_mode[True]
        paired_results.append({
            "without_reranking": without_reranking,
            "with_reranking": with_reranking,
            "comparison": classify_comparison(
                without_reranking,
                with_reranking
            )
        })

    return paired_results


def reserve_output_paths(output_directory):
    output_directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    base = f"retrieval_ab_comparison_{timestamp}"
    json_path = output_directory / f"{base}.json"
    csv_path = output_directory / f"{base}.csv"

    if json_path.exists() or csv_path.exists():
        raise FileExistsError(
            "Benchmark output already exists; refusing to overwrite it."
        )

    return json_path, csv_path


def export_results(payload, output_directory):
    json_path, csv_path = reserve_output_paths(output_directory)
    with json_path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    csv_fields = [
        "question_id", "question", "answerable", "relevant_sources",
        "a_retrieved_sources", "a_precision@5", "a_recall@5", "a_mrr",
        "a_latency_seconds", "b_retrieved_sources", "b_precision@5",
        "b_recall@5", "b_mrr", "b_latency_seconds", "classification",
        "metric_delta_sum", "relevant_sources_removed"
    ]

    with csv_path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=csv_fields)
        writer.writeheader()
        for paired in payload["per_question"]:
            a = paired["without_reranking"]
            b = paired["with_reranking"]
            comparison = paired["comparison"]
            writer.writerow({
                "question_id": a["question_id"],
                "question": a["question"],
                "answerable": a["answerable"],
                "relevant_sources": json.dumps(a["relevant_sources"]),
                "a_retrieved_sources": json.dumps(a["retrieved_sources"]),
                "a_precision@5": a["metrics"]["precision@5"],
                "a_recall@5": a["metrics"]["recall@5"],
                "a_mrr": a["metrics"]["mrr"],
                "a_latency_seconds": a["latency_seconds"],
                "b_retrieved_sources": json.dumps(b["retrieved_sources"]),
                "b_precision@5": b["metrics"]["precision@5"],
                "b_recall@5": b["metrics"]["recall@5"],
                "b_mrr": b["metrics"]["mrr"],
                "b_latency_seconds": b["latency_seconds"],
                "classification": comparison["classification"],
                "metric_delta_sum": comparison["metric_delta_sum"],
                "relevant_sources_removed": json.dumps(
                    comparison["relevant_sources_removed"]
                )
            })

    return json_path, csv_path


def run_comparison():
    records = EvaluationDatasetLoader().to_evaluation_records()
    if len(records) != 20:
        raise ValueError(
            f"Expected the 20-question benchmark, found {len(records)}."
        )

    documents = load_benchmark_documents(COLLECTION_NAME)
    retriever = HybridRetriever(
        documents=documents,
        collection_name=COLLECTION_NAME
    )
    try:
        per_question = build_comparison(records, retriever)
    except BaseException as error:
        raise_with_cleanup(error, (retriever,))
    else:
        close_resources((retriever,))

    rows_a = [row["without_reranking"] for row in per_question]
    rows_b = [row["with_reranking"] for row in per_question]
    classifications = {
        category: [
            row["without_reranking"]["question_id"]
            for row in per_question
            if row["comparison"]["classification"] == category
        ]
        for category in ("improved", "worsened", "unchanged")
    }
    summary = {
        "without_reranking": aggregate_configuration(rows_a),
        "with_reranking": aggregate_configuration(rows_b),
        "question_classifications": classifications,
        "unanswerable_questions": [
            row["without_reranking"]["question_id"]
            for row in per_question
            if not row["without_reranking"]["answerable"]
        ],
        "questions_where_reranking_removed_relevant_sources": [
            row["without_reranking"]["question_id"]
            for row in per_question
            if row["comparison"]["relevant_sources_removed"]
        ]
    }
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "collection_name": COLLECTION_NAME,
        "total_questions": len(records),
        "summary": summary,
        "per_question": per_question
    }

    output_directory = PROJECT_ROOT / EVALUATION_CONFIG["output_directory"]
    json_path, csv_path = export_results(payload, output_directory)
    print("A/B benchmark completed.")
    print(json.dumps(summary, indent=2))
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")
    return {
        "payload": payload,
        "report_paths": [str(json_path), str(csv_path)],
    }


def main():
    return run_comparison()


if __name__ == "__main__":
    main()
