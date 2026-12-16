from pathlib import Path

from configs.benchmark_sources import BENCHMARK_SOURCES
from configs.qdrant_config import QDRANT_CONFIG


BENCHMARK_COLLECTION_NAME = "advanced_rag_benchmark"
_PENDING_BENCHMARK_CLIENTS = []


def _close_benchmark_client(client):
    from src.evaluation.resource_cleanup import close_resources

    try:
        close_resources((client,))
    except BaseException:
        if not any(pending is client for pending in _PENDING_BENCHMARK_CLIENTS):
            _PENDING_BENCHMARK_CLIENTS.append(client)
        raise


def _retry_pending_benchmark_client_cleanup():
    from src.evaluation.resource_cleanup import close_resources

    retained = []
    errors = []
    for client in _PENDING_BENCHMARK_CLIENTS:
        try:
            close_resources((client,))
        except BaseException as error:
            retained.append(client)
            errors.append(error)
    _PENDING_BENCHMARK_CLIENTS[:] = retained

    if not errors:
        return
    if len(errors) == 1:
        raise errors[0]
    if all(isinstance(error, Exception) for error in errors):
        raise ExceptionGroup("Benchmark client cleanup retries failed", errors)
    raise BaseExceptionGroup("Benchmark client cleanup retries failed", errors)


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

    if collection_name != BENCHMARK_COLLECTION_NAME:
        raise ValueError(
            f"Evaluation may only read {BENCHMARK_COLLECTION_NAME}."
        )

    storage_path = Path(QDRANT_CONFIG["storage_path"])
    if not storage_path.exists():
        raise FileNotFoundError(
            f"Qdrant storage was not found: {storage_path}"
        )

    # Do not open another local client while a previous failed close may still
    # own the benchmark storage lock.
    _retry_pending_benchmark_client_cleanup()

    client = None
    documents = []
    try:
        client = QdrantClient(path=str(storage_path))
        if not client.collection_exists(collection_name):
            raise ValueError(
                f"Benchmark collection does not exist: {collection_name}"
            )
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=BENCHMARK_COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            for point in points:
                payload = point.payload or {}
                content = payload.get("content", "")
                if content:
                    documents.append({
                        "id": point.id,
                        "content": content,
                        "metadata": payload.get("metadata", {})
                    })
            if offset is None:
                break
    except BaseException as error:
        if client is not None:
            try:
                _close_benchmark_client(client)
            except BaseException as cleanup_error:
                raise error from cleanup_error
        raise
    else:
        _close_benchmark_client(client)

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
