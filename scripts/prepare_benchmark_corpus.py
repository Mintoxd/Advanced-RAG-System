import sys
import json
import uuid
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_sources import BENCHMARK_SOURCES
from src.ingestion.pipeline import IngestionPipeline
from src.chunking.pipeline import ChunkingPipeline
from src.embeddings.pipeline import EmbeddingPipeline
from configs.qdrant_config import QDRANT_CONFIG
from qdrant_client import QdrantClient
from src.evaluation.benchmark_collection_lifecycle import (
    BENCHMARK_COLLECTION,
    STAGING_PREFIX,
    cleanup_staging_collection,
    promote_staging_collection,
    validate_staging_collection,
)
from scripts.verify_benchmark_corpus import verify_manifest


RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "benchmark_corpus"
EVALUATION_DIRECTORY = PROJECT_ROOT / "data" / "evaluation"

DATASET_PATH = EVALUATION_DIRECTORY / "rag_evaluation_dataset.json"

SOURCE_MAPPING_PATH = (
    EVALUATION_DIRECTORY / "source_chunk_mapping.json"
)

GROUND_TRUTH_PATH = (
    EVALUATION_DIRECTORY / "retrieval_ground_truth.json"
)

APPLICATION_COLLECTION = "advanced_rag_documents"


def save_json(data, file_path):

    file_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=file_path.parent,
            prefix=f"{file_path.name}.", suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(data, file, indent=4, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, file_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def validate_source_files():

    if RAW_DATA_DIRECTORY.resolve() != (
        PROJECT_ROOT / "data" / "raw" / "benchmark_corpus"
    ).resolve():
        raise ValueError("Benchmark input directory does not match the configured path.")

    verified_paths = verify_manifest()

    pdf_files = {
        file.name
        for file in RAW_DATA_DIRECTORY.glob("*.pdf")
    }

    expected_files = set(BENCHMARK_SOURCES.keys())

    verified_files = {path.name for path in verified_paths}
    missing_files = expected_files - pdf_files
    if verified_files != expected_files:
        raise ValueError("Verified benchmark files differ from the configured source inventory.")
    unexpected_files = pdf_files - expected_files

    if missing_files:
        raise FileNotFoundError(
            f"Missing benchmark PDFs: {sorted(missing_files)}"
        )

    if unexpected_files:
        print(
            "WARNING: Unexpected PDFs will not be included:",
            sorted(unexpected_files)
        )

    return sorted(expected_files)


def build_source_mapping(chunks):

    mapping = {}

    for filename, source_id in BENCHMARK_SOURCES.items():

        source_chunks = [
            chunk for chunk in chunks
            if chunk["metadata"].get("source_id") == source_id
        ]

        mapping[source_id] = {
            "filename": filename,
            "chunk_count": len(source_chunks),
            "chunk_ids": [
                chunk["metadata"]["chunk_id"]
                for chunk in source_chunks
            ]
        }

    return mapping


def build_retrieval_ground_truth():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    ground_truth = []

    for question in dataset["questions"]:

        relevant_sources = []

        for filename in question["relevant_sources"]:

            if filename not in BENCHMARK_SOURCES:
                raise ValueError(
                    f"Unknown source in question {question['id']}: "
                    f"{filename}"
                )

            relevant_sources.append(
                BENCHMARK_SOURCES[filename]
            )

        ground_truth.append({
            "question_id": question["id"],
            "question": question["question"],
            "answerable": question["answerable"],
            "relevant_sources": relevant_sources
        })

    return ground_truth


def _index_staging_chunks(chunks, staging_name):
    pipeline = None
    operation_error = None
    cleanup_error = None
    stored_count = None
    try:
        pipeline = EmbeddingPipeline(collection_name=staging_name)
        stored_count = pipeline.index_chunks(chunks)
        if stored_count != len(chunks):
            raise RuntimeError(
                f"Expected {len(chunks)} stored chunks, got {stored_count}."
            )
    except BaseException as error:
        operation_error = error
    finally:
        if pipeline is not None:
            try:
                pipeline.close()
            except BaseException as error:
                cleanup_error = error
    if operation_error and cleanup_error:
        raise BaseExceptionGroup(
            "Staging indexing and resource cleanup both failed.",
            [operation_error, cleanup_error],
        )
    if operation_error:
        raise operation_error
    if cleanup_error:
        raise cleanup_error
    return stored_count


def _cleanup_stage_and_client(client, staging_name):
    errors = []
    if client is not None:
        try:
            cleanup_staging_collection(client, staging_name)
        except BaseException as error:
            errors.append(error)
        try:
            client.close()
        except BaseException as error:
            errors.append(error)
    return errors


def main():
    print("\n" + "=" * 60)
    print("ADVANCED RAG: BENCHMARK CORPUS PREPARATION")
    print("=" * 60)

    # All input and dataset validation happens before any Qdrant client is opened.
    print("\n[1/6] Validating benchmark PDFs and manifest...")
    expected_files = validate_source_files()
    print(f"Found {len(expected_files)} expected benchmark PDFs.")

    print("\n[2/6] Ingesting benchmark documents...")
    ingestion_pipeline = IngestionPipeline()
    ingestion_results = [
        ingestion_pipeline.process_file(RAW_DATA_DIRECTORY / filename)
        for filename in expected_files
    ]
    failed_files = [result for result in ingestion_results if result["status"] != "success"]
    if failed_files:
        raise RuntimeError(
            f"Benchmark ingestion did not succeed for all files: {failed_files}; "
            "active benchmark collection remains unchanged."
        )
    documents = [
        document for result in ingestion_results for document in result["documents"]
    ]
    if not documents:
        raise RuntimeError("No documents were extracted.")
    print(f"Successfully processed {len(ingestion_results)} files.")
    print(f"Extracted document pages: {len(documents)}")

    print("\n[3/6] Assigning stable source IDs...")
    for document in documents:
        filename = document["metadata"]["filename"]
        if filename not in BENCHMARK_SOURCES:
            raise ValueError(f"No source ID registered for {filename}")
        document["metadata"]["source_id"] = BENCHMARK_SOURCES[filename]
        document["metadata"]["source_filename"] = filename

    print("\n[4/6] Chunking benchmark documents...")
    chunks = ChunkingPipeline(strategy="recursive").process_documents(documents)
    if not chunks:
        raise RuntimeError("No chunks were generated.")
    chunk_ids = [chunk["metadata"]["chunk_id"] for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")
    source_mapping = build_source_mapping(chunks)
    empty_sources = [
        details["filename"] for details in source_mapping.values()
        if details["chunk_count"] == 0
    ]
    if empty_sources:
        raise RuntimeError(f"No chunks were generated for benchmark sources: {empty_sources}")
    print(f"Generated {len(chunks)} chunks.")

    # Dataset validity is established before a staging collection is created.
    ground_truth = build_retrieval_ground_truth()

    staging_name = f"{STAGING_PREFIX}{uuid.uuid4().hex}"
    print(f"\n[5/6] Indexing isolated staging collection {staging_name}...")
    client = None
    operation_error = None
    stored_count = None
    try:
        stored_count = _index_staging_chunks(chunks, staging_name)
        client = QdrantClient(path=QDRANT_CONFIG["storage_path"])
        validation = validate_staging_collection(client, staging_name, chunks)
        if validation["point_count"] != len(chunks):
            raise RuntimeError("Staging point validation returned an unexpected count.")
        promoted = promote_staging_collection(
            client, staging_name, chunks, active_name=BENCHMARK_COLLECTION
        )
        if promoted["point_count"] != len(chunks):
            raise RuntimeError("Promoted benchmark collection failed count validation.")
    except BaseException as error:
        operation_error = error

    cleanup_errors = _cleanup_stage_and_client(client, staging_name)
    if client is None:
        # The indexing pipeline has already closed its client. Reopen only to
        # remove a failed stage, and report explicitly if that cannot be done.
        cleanup_client = None
        try:
            cleanup_client = QdrantClient(path=QDRANT_CONFIG["storage_path"])
        except BaseException as error:
            cleanup_errors.append(error)
        else:
            cleanup_errors.extend(
                _cleanup_stage_and_client(cleanup_client, staging_name)
            )
    if operation_error and cleanup_errors:
        cleanup_group = BaseExceptionGroup(
            "Benchmark staging cleanup failed.", cleanup_errors
        )
        raise operation_error from cleanup_group
    if operation_error:
        raise operation_error
    if cleanup_errors:
        raise BaseExceptionGroup("Benchmark staging cleanup failed.", cleanup_errors)

    print(f"Promoted {promoted['point_count']} verified chunks to {BENCHMARK_COLLECTION}.")

    print("\n[6/6] Exporting evaluation mappings...")
    mapping_output = {
        "collection_name": BENCHMARK_COLLECTION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_sources": len(source_mapping),
        "total_chunks": len(chunks),
        "sources": source_mapping,
    }
    save_json(mapping_output, SOURCE_MAPPING_PATH)
    ground_truth_output = {
        "dataset_name": "Advanced RAG Benchmark Dataset",
        "total_questions": len(ground_truth),
        "questions": ground_truth,
    }
    save_json(ground_truth_output, GROUND_TRUTH_PATH)

    print("\n" + "=" * 60)
    print("BENCHMARK CORPUS PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Source documents: {len(source_mapping)}")
    print(f"Extracted pages: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Stored vectors: {stored_count}")
    print(f"Evaluation questions: {len(ground_truth)}")
    print(f"\nQdrant collection: {BENCHMARK_COLLECTION}")
    print(f"\nGenerated files:\n- {SOURCE_MAPPING_PATH}\n- {GROUND_TRUTH_PATH}")
    print("\nAll benchmark preparation steps completed successfully.")


if __name__ == "__main__":
    main()
