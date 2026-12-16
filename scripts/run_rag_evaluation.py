import sys
import json
import argparse
import asyncio

import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

from src.generation.rag_pipeline import RAGPipeline
from src.evaluation.dataset_loader import EvaluationDatasetLoader
from src.evaluation.automated_evaluator import AutomatedRAGEvaluator
from src.evaluation.benchmark_validation import load_benchmark_documents
from src.evaluation.resource_cleanup import close_resources, raise_with_cleanup

from configs.evaluation_config import EVALUATION_CONFIG


COLLECTION_NAME = "advanced_rag_benchmark"


# --------------------------------------------------
# CONVERT NESTED DATA FOR CSV
# --------------------------------------------------

def prepare_csv(dataframe):

    for column in dataframe.columns:

        dataframe[column] = dataframe[column].apply(
            lambda value: (
                json.dumps(
                    value,
                    ensure_ascii=False,
                    default=str
                )
                if isinstance(value, (dict, list))
                else value
            )
        )

    return dataframe


def build_report_payload(results, status_summary):
    """Wrap results with status metadata while preserving the result schema."""
    return {**status_summary, "results": results}


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

async def run_evaluation(question_id=None):
    rag_pipeline = None
    evaluator = None
    report_paths = []
    try:

        print("\n" + "=" * 65)
        print("ADVANCED RAG SYSTEM - AUTOMATED EVALUATION")
        print("=" * 65)

        # STEP 1: LOAD DATASET

        print("\n[1/5] Loading evaluation dataset...")

        dataset_loader = EvaluationDatasetLoader()

        records = dataset_loader.to_evaluation_records()

        if question_id:

            records = [
                record
                for record in records
                if record["question_id"] == question_id
            ]

            if not records:
                raise ValueError(
                    f"Question {question_id} not found."
                )

        statistics = dataset_loader.get_statistics()

        print("Dataset statistics:", statistics)
        print("Questions selected:", len(records))

        # STEP 2: LOAD BENCHMARK DOCUMENTS

        print("\n[2/5] Loading benchmark documents...")

        documents = load_benchmark_documents(COLLECTION_NAME)

        # STEP 3: INITIALIZE RAG PIPELINE

        print("\n[3/5] Initializing RAG pipeline...")

        rag_pipeline = RAGPipeline(
            documents=documents,
            collection_name=COLLECTION_NAME
        )

        print("RAG pipeline initialized.")

        # STEP 4: INITIALIZE EVALUATOR

        print("\n[4/5] Initializing evaluation engine...")

        evaluator = AutomatedRAGEvaluator(
            rag_pipeline=rag_pipeline
        )

        print("Evaluation engine initialized.")

        # STEP 5: RUN EVALUATION

        print("\n[5/5] Starting evaluation...")

        results = await evaluator.run(records)
        status_summary = evaluator.status_summary

        # EXPORT RESULTS

        output_directory = (
            PROJECT_ROOT
            / EVALUATION_CONFIG["output_directory"]
        )

        output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")

        suffix = (
            question_id
            if question_id
            else "full"
        )

        json_path = (
            output_directory
            / f"rag_evaluation_{suffix}_{timestamp}.json"
        )

        csv_path = (
            output_directory
            / f"rag_evaluation_{suffix}_{timestamp}.csv"
        )

        # EXPORT JSON

        if EVALUATION_CONFIG["export_json"]:

            with json_path.open("x", encoding="utf-8") as file:

                json.dump(
                    build_report_payload(results, status_summary),
                    file,
                    indent=4,
                    ensure_ascii=False,
                    default=str
                )

            print("\nJSON exported:", json_path)
            report_paths.append(str(json_path))

        # EXPORT CSV

        if EVALUATION_CONFIG["export_csv"]:

            dataframe = pd.DataFrame(results)
            dataframe["evaluation_status"] = status_summary["evaluation_status"]
            dataframe["metric_failure_summary"] = json.dumps(
                status_summary["metric_failure_summaries"],
                ensure_ascii=False,
            )

            dataframe = prepare_csv(dataframe)

            with csv_path.open("x", encoding="utf-8-sig", newline="") as file:
                dataframe.to_csv(file, index=False)

            print("CSV exported:", csv_path)
            report_paths.append(str(csv_path))

        # COMPLETION

        print("\n" + "=" * 65)
        print("AUTOMATED EVALUATION FINISHED")
        print("=" * 65)

        print("Total evaluated:", len(results))
        print("Status:", status_summary["evaluation_status"])
    except BaseException as error:
        raise_with_cleanup(error, (evaluator, rag_pipeline))
    else:
        close_resources((evaluator, rag_pipeline))
        return {
            "results": results,
            **status_summary,
            "report_paths": report_paths,
        }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--question-id",
        type=str,
        default=None,
        help="Evaluate one question, for example Q01."
    )
    args = parser.parse_args()
    return await run_evaluation(question_id=args.question_id)

if __name__ == "__main__":

    asyncio.run(main())
