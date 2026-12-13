import sys
import json
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_sources import BENCHMARK_SOURCES
from src.ingestion.pipeline import IngestionPipeline
from src.chunking.pipeline import ChunkingPipeline
from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore


RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "benchmark_corpus"
EVALUATION_DIRECTORY = PROJECT_ROOT / "data" / "evaluation"

DATASET_PATH = EVALUATION_DIRECTORY / "rag_evaluation_dataset.json"

SOURCE_MAPPING_PATH = (
    EVALUATION_DIRECTORY / "source_chunk_mapping.json"
)

GROUND_TRUTH_PATH = (
    EVALUATION_DIRECTORY / "retrieval_ground_truth.json"
)

BENCHMARK_COLLECTION = "advanced_rag_benchmark"


def save_json(data, file_path):

    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def validate_source_files():

    if not RAW_DATA_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Benchmark directory not found: {RAW_DATA_DIRECTORY}"
        )

    pdf_files = {
        file.name
        for file in RAW_DATA_DIRECTORY.glob("*.pdf")
    }

    expected_files = set(BENCHMARK_SOURCES.keys())

    missing_files = expected_files - pdf_files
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


def main():

    print("\n" + "=" * 60)
    print("ADVANCED RAG: BENCHMARK CORPUS PREPARATION")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Validate benchmark files
    # --------------------------------------------------

    print("\n[1/6] Validating benchmark PDFs...")

    expected_files = validate_source_files()

    print(f"Found {len(expected_files)} expected PDF files.")

    # --------------------------------------------------
    # 2. Ingest documents
    # --------------------------------------------------

    print("\n[2/6] Ingesting benchmark documents...")

    ingestion_pipeline = IngestionPipeline()

    ingestion_result = ingestion_pipeline.process_directory(
        RAW_DATA_DIRECTORY
    )

    if ingestion_result["failed_files"] > 0:
        raise RuntimeError(
            f"Ingestion failed for "
            f"{ingestion_result['failed_files']} files: "
            f"{ingestion_result['errors']}"
        )

    documents = ingestion_result["processed_documents"]

    if not documents:
        raise RuntimeError("No documents were extracted.")

    print(
        f"Successfully processed "
        f"{ingestion_result['successful_files']} files."
    )

    print(f"Extracted document pages: {len(documents)}")

    # --------------------------------------------------
    # 3. Attach stable source IDs
    # --------------------------------------------------

    print("\n[3/6] Assigning source IDs...")

    for document in documents:

        filename = document["metadata"]["filename"]

        if filename not in BENCHMARK_SOURCES:
            raise ValueError(
                f"No source ID registered for {filename}"
            )

        document["metadata"]["source_id"] = (
            BENCHMARK_SOURCES[filename]
        )

        document["metadata"]["source_filename"] = filename

    # --------------------------------------------------
    # 4. Chunk documents
    # --------------------------------------------------

    print("\n[4/6] Chunking benchmark documents...")

    chunking_pipeline = ChunkingPipeline(
        strategy="recursive"
    )

    chunks = chunking_pipeline.process_documents(documents)

    if not chunks:
        raise RuntimeError("No chunks were generated.")

    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    print(f"Generated {len(chunks)} chunks.")

    # --------------------------------------------------
    # 5. Generate embeddings and store in Qdrant
    # --------------------------------------------------

    print("\n[5/6] Generating embeddings and storing chunks...")

    embedding_engine = EmbeddingEngine()

    vector_store = None

    try:

        vector_store = VectorStore(
            collection_name=BENCHMARK_COLLECTION,
            recreate=True
        )

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        vectors = embedding_engine.embed_documents(texts)

        if len(vectors) != len(chunks):
            raise RuntimeError(
                "Embedding count does not match chunk count."
            )

        stored_count = vector_store.store_chunks(
            chunks,
            vectors
        )

        print(f"Generated {len(vectors)} embeddings.")
        print(f"Stored {stored_count} chunks in Qdrant.")

    finally:

        if vector_store is not None:
            vector_store.close()

    # --------------------------------------------------
    # 6. Export source mappings and ground truth
    # --------------------------------------------------

    print("\n[6/6] Exporting evaluation mappings...")

    source_mapping = build_source_mapping(chunks)

    mapping_output = {
        "collection_name": BENCHMARK_COLLECTION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_sources": len(source_mapping),
        "total_chunks": len(chunks),
        "sources": source_mapping
    }

    save_json(
        mapping_output,
        SOURCE_MAPPING_PATH
    )

    ground_truth = build_retrieval_ground_truth()

    ground_truth_output = {
        "dataset_name": "Advanced RAG Benchmark Dataset",
        "total_questions": len(ground_truth),
        "questions": ground_truth
    }

    save_json(
        ground_truth_output,
        GROUND_TRUTH_PATH
    )

    # --------------------------------------------------
    # Final summary
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("BENCHMARK CORPUS PREPARATION COMPLETE")
    print("=" * 60)

    print(f"Source documents: {len(source_mapping)}")
    print(f"Extracted pages: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")
    print(f"Stored vectors: {stored_count}")
    print(f"Evaluation questions: {len(ground_truth)}")

    print(f"\nQdrant collection: {BENCHMARK_COLLECTION}")

    print("\nGenerated files:")
    print(f"- {SOURCE_MAPPING_PATH}")
    print(f"- {GROUND_TRUTH_PATH}")

    print("\nSource-wise chunk counts:")

    for source_id, details in source_mapping.items():

        print(
            f"{source_id}: "
            f"{details['chunk_count']} chunks "
            f"({details['filename']})"
        )

    print("\nAll benchmark preparation steps completed successfully.")


if __name__ == "__main__":
    main()