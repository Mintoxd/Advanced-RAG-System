from pathlib import Path

from configs.benchmark_sources import BENCHMARK_SOURCES
from configs.qdrant_config import QDRANT_CONFIG


def inspect_source_inventory(documents, expected_sources):
    if not documents:
        raise ValueError("Benchmark collection contains no documents.")

    filenames = set()
    for document in documents:
        metadata = document.get("metadata") or {}
        filename = metadata.get("filename")
        filenames.add(filename if filename else "<missing filename>")

    expected = set(expected_sources)
    return {
        "document_count": len(documents),
        "filenames": sorted(filenames),
        "missing_sources": sorted(expected - filenames),
        "unexpected_sources": sorted(filenames - expected)
    }


def validate_source_inventory(documents, expected_sources):
    inventory = inspect_source_inventory(documents, expected_sources)

    if inventory["missing_sources"] or inventory["unexpected_sources"]:
        raise ValueError(
            "Benchmark source validation failed. "
            f"Missing expected sources: {inventory['missing_sources']}; "
            f"unexpected sources: {inventory['unexpected_sources']}."
        )

    return inventory


def load_benchmark_documents(collection_name):
    from qdrant_client import QdrantClient

    from src.embeddings.vector_store import VectorStore

    storage_path = Path(QDRANT_CONFIG["storage_path"])
    if not storage_path.exists():
        raise FileNotFoundError(
            f"Qdrant storage was not found: {storage_path}"
        )

    client = QdrantClient(path=str(storage_path))
    try:
        if not client.collection_exists(collection_name):
            raise ValueError(
                f"Benchmark collection does not exist: {collection_name}"
            )
    finally:
        client.close()

    vector_store = VectorStore(collection_name=collection_name)
    try:
        documents = vector_store.get_all_documents()
    finally:
        vector_store.close()

    inventory = validate_source_inventory(
        documents,
        BENCHMARK_SOURCES.keys()
    )

    print(f"Benchmark collection: {collection_name}")
    print(f"Documents loaded: {inventory['document_count']}")
    print(f"Source filenames: {inventory['filenames']}")
    print("Missing expected sources: []")
    print("Unexpected sources: []")

    return documents
