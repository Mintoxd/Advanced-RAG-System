from pathlib import Path
import hashlib
import json
import threading
import time
from types import SimpleNamespace

import pytest
from configs.qdrant_config import QDRANT_CONFIG
from src.embeddings.vector_store import VectorStore
import src.embeddings.vector_store as vector_store_module
import src.generation.rag_pipeline as rag_pipeline_module
from frontend.services import application_service as module
from frontend.services.application_service import (
    ApplicationService, ApplicationServiceDegradedError,
    ApplicationServiceError
)
from src.generation.rag_pipeline import RAGPipeline


def doc(chunk_id, filename, file_hash):
    return {"id": chunk_id, "content": filename,
            "metadata": {"chunk_id": chunk_id, "filename": filename,
                         "file_hash": file_hash}}


class State:
    documents = []
    events = []
    active = 0
    fail_index = False
    fail_delete = False
    fail_delete_hashes = set()
    fail_store_close = False
    fail_embedding_close = False
    journal_path = None
    journal_seen_before_index = False
    rag_journal_snapshots = []


class Store:
    def __init__(self, collection_name=None, recreate=False):
        assert collection_name == "advanced_rag_documents"
        assert recreate is False
        assert State.active == 0
        State.active += 1
        State.events.append(("store_open",))
    def get_all_documents(self):
        return list(State.documents)
    def delete_by_file_hash(self, file_hash):
        State.events.append(("delete", file_hash))
        if State.fail_delete or file_hash in State.fail_delete_hashes:
            raise RuntimeError("delete failed")
        State.documents = [
            d for d in State.documents
            if d["metadata"].get("file_hash") != file_hash
        ]
    def close(self):
        State.events.append(("store_close",))
        State.active -= 1
        if State.fail_store_close:
            raise RuntimeError("Qdrant store close failed")


class Embedder:
    def __init__(self, collection_name=None):
        assert collection_name == "advanced_rag_documents"
        assert State.active == 0
        State.active += 1
        State.events.append(("embed_open",))
        self.vector_store = self
    def index_chunks(self, chunks):
        State.events.append(("index",))
        journal = json.loads(State.journal_path.read_text(encoding="utf-8"))
        indexed_hashes = {
            chunk["metadata"]["file_hash"] for chunk in chunks
        }
        State.journal_seen_before_index = any(
            entry["file_hash"] in indexed_hashes
            and entry["operation_status"] == "indexing"
            for entry in journal["entries"]
        )
        # Simulate a partial Qdrant batch write before a later failure.
        State.documents.extend(chunks)
        if State.fail_index:
            raise RuntimeError("index failed")
        return len(chunks)
    def get_all_documents(self):
        return list(State.documents)
    def close(self):
        State.events.append(("embed_close",))
        State.active -= 1
        if State.fail_embedding_close:
            raise RuntimeError("embedding client close failed")


class Ingest:
    def process_file(self, path):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        return {"status": "success", "documents": [{
            "content": "retrieval augmented generation text",
            "metadata": {"filename": Path(path).name, "file_hash": digest,
                         "document_id": "new-doc"}
        }]}


class Chunker:
    def __init__(self, strategy):
        assert strategy == "recursive"
    def process_documents(self, documents):
        return [{"content": d["content"], "metadata": {
            **d["metadata"], "chunk_id": "new-chunk"
        }} for d in documents]


class RAG:
    def __init__(self, documents, collection_name=None):
        assert collection_name == "advanced_rag_documents"
        assert documents
        assert State.active == 0
        State.active += 1
        State.events.append(("rag_open", len(documents)))
        self.documents = list(documents)
        self.ask_kwargs = None
        if State.journal_path.exists():
            State.rag_journal_snapshots.append(
                json.loads(State.journal_path.read_text(encoding="utf-8"))
            )
        else:
            State.rag_journal_snapshots.append(None)
    def ask(self, **kwargs):
        self.ask_kwargs = kwargs
        return {"answer": "mock answer"}
    def close(self):
        State.events.append(("rag_close",))
        State.active -= 1


@pytest.fixture
def service(monkeypatch, tmp_path):
    State.documents, State.events = [], []
    State.active = 0
    State.fail_index = State.fail_delete = False
    State.fail_delete_hashes = set()
    State.fail_store_close = False
    State.fail_embedding_close = False
    State.journal_path = tmp_path / "application" / "indexing_recovery.json"
    State.journal_seen_before_index = False
    State.rag_journal_snapshots = []
    monkeypatch.setattr(module, "VectorStore", Store)
    monkeypatch.setattr(module, "EmbeddingPipeline", Embedder)
    monkeypatch.setattr(module, "IngestionPipeline", Ingest)
    monkeypatch.setattr(module, "ChunkingPipeline", Chunker)
    monkeypatch.setattr(module, "RAGPipeline", RAG)
    return ApplicationService(
        upload_directory=tmp_path / "uploads",
        recovery_journal_path=State.journal_path
    )


def test_initialize_empty_collection(service):
    result = service.initialize()
    assert result["document_count"] == 0
    assert service.rag_pipeline is None
    assert State.active == 0


@pytest.mark.parametrize("read_fails", [True, False])
def test_read_documents_preserves_primary_error_and_propagates_close_error(
    service, monkeypatch, read_fails
):
    read_error = RuntimeError("document read failed")
    close_error = RuntimeError("store close failed")

    class FailingStore:
        def __init__(self, **kwargs):
            pass

        def get_all_documents(self):
            if read_fails:
                raise read_error
            return [{"id": "document"}]

        def close(self):
            raise close_error

    store = FailingStore()
    monkeypatch.setattr(module, "VectorStore", lambda **kwargs: store)

    expected_error = read_error if read_fails else close_error
    with pytest.raises(RuntimeError) as raised:
        service._read_documents()

    assert raised.value is expected_error
    assert service._pending_document_stores == [store]
    if read_fails:
        assert raised.value.__cause__ is close_error


def test_read_documents_retries_pending_store_before_opening_another(
    service, monkeypatch
):
    stores = []
    events = []

    class RetryStore:
        def __init__(self):
            self.close_attempts = 0
            events.append(("open", len(stores)))

        def get_all_documents(self):
            events.append(("read", len(stores)))
            return [{"id": f"document-{len(stores)}"}]

        def close(self):
            self.close_attempts += 1
            events.append(("close", len(stores), self.close_attempts))
            if self is stores[0] and self.close_attempts < 3:
                raise RuntimeError("temporary store close failed")

    def create_store(**kwargs):
        store = RetryStore()
        stores.append(store)
        return store

    monkeypatch.setattr(module, "VectorStore", create_store)

    with pytest.raises(RuntimeError, match="close failed"):
        service._read_documents()
    first_store = stores[0]
    assert service._pending_document_stores == [first_store]

    with pytest.raises(RuntimeError, match="close failed"):
        service._read_documents()
    assert stores == [first_store]
    assert service._pending_document_stores == [first_store]

    assert service._read_documents() == [{"id": "document-2"}]
    assert first_store.close_attempts == 3
    assert service._pending_document_stores == []
    assert len(stores) == 2
    assert events[:4] == [
        ("open", 0), ("read", 1), ("close", 1, 1), ("close", 1, 2)
    ]


def test_service_close_retries_pending_document_store(service, monkeypatch):
    attempts = []

    class CloseRetryStore:
        def get_all_documents(self):
            return [{"id": "document"}]

        def close(self):
            attempts.append("close")
            if len(attempts) == 1:
                raise RuntimeError("temporary store close failed")

    store = CloseRetryStore()
    monkeypatch.setattr(module, "VectorStore", lambda **kwargs: store)
    with pytest.raises(RuntimeError, match="close failed"):
        service._read_documents()
    assert service._pending_document_stores == [store]

    service.close()

    assert attempts == ["close", "close"]
    assert service._pending_document_stores == []
    assert service.initialized is False


def test_read_documents_closes_store_after_success(service, monkeypatch):
    documents = [{"id": "document"}]

    class SuccessfulStore:
        closed = False

        def get_all_documents(self):
            return documents

        def close(self):
            self.closed = True

    store = SuccessfulStore()
    monkeypatch.setattr(module, "VectorStore", lambda **kwargs: store)

    assert service._read_documents() == documents
    assert store.closed is True


def test_read_failure_closes_store_without_retaining_successful_cleanup(
    service, monkeypatch
):
    read_error = RuntimeError("document read failed")

    class ReadFailureStore:
        closed = False

        def get_all_documents(self):
            raise read_error

        def close(self):
            self.closed = True

    store = ReadFailureStore()
    monkeypatch.setattr(module, "VectorStore", lambda **kwargs: store)

    with pytest.raises(RuntimeError) as raised:
        service._read_documents()

    assert raised.value is read_error
    assert store.closed is True
    assert service._pending_document_stores == []


def test_initialize_existing_documents_and_hashes(service):
    persisted_hash = hashlib.sha256(b"persisted").hexdigest()
    existing = doc("c1", "existing.txt", persisted_hash)
    State.documents = [existing]
    service.initialize()
    assert service.rag_pipeline.documents == [existing]
    assert service.known_file_hashes == {persisted_hash}


def test_initialize_skips_malformed_records_and_keeps_valid_documents(service):
    valid_hash = hashlib.sha256(b"valid persisted file").hexdigest()
    valid = doc("valid-chunk", "valid.txt", valid_hash)
    State.documents = [
        None,
        {"id": "bad-content", "content": ["not", "text"], "metadata": {}},
        {"id": "bad-metadata", "content": "still usable", "metadata": "invalid"},
        {"id": "list-hash", "content": "list hash", "metadata": {
            "file_hash": ["a" * 64], "chunk_id": "list-hash",
        }},
        {"id": "dict-hash", "content": "dict hash", "metadata": {
            "file_hash": {"value": "a" * 64}, "chunk_id": "dict-hash",
        }},
        valid,
    ]

    service.initialize()

    assert [item["id"] for item in service.documents] == [
        "bad-metadata", "list-hash", "dict-hash", "valid-chunk",
    ]
    assert service.documents[0]["metadata"] == {"chunk_id": "bad-metadata"}
    assert service.known_file_hashes == {valid_hash}
    assert [item["id"] for item in service.rag_pipeline.documents] == [
        "bad-metadata", "list-hash", "dict-hash", "valid-chunk",
    ]


def test_activation_handles_missing_file_hash_and_document_id(service):
    valid_hash = hashlib.sha256(b"file without document id").hexdigest()
    documents = [
        {"id": "no-hash", "content": "no file hash", "metadata": {
            "filename": "legacy.txt",
        }},
        {"id": "no-document-id", "content": "hash identity", "metadata": {
            "file_hash": valid_hash,
        }},
    ]

    service._activate_documents(documents)
    service.initialized = True

    assert service.known_file_hashes == {valid_hash}
    inventory = service.get_document_inventory()
    assert len(inventory) == 2
    assert {record["identity_type"] for record in inventory} == {"file_hash", "chunk"}
    assert {record["identity"] for record in inventory} == {valid_hash, 0}


def test_activation_uses_document_id_fallback_when_file_hash_is_missing(service):
    service._activate_documents([{
        "id": "chunk-one", "content": "legacy chunk", "metadata": {
            "document_id": "legacy-document",
        },
    }])
    service.initialized = True

    inventory = service.get_document_inventory()

    assert len(inventory) == 1
    assert inventory[0]["identity_type"] == "document_id"
    assert inventory[0]["identity"] == "legacy-document"
    assert service.known_file_hashes == set()


@pytest.mark.parametrize("invalid_hash", [["a" * 64], {"hash": "a" * 64}])
def test_activation_rejects_unhashable_file_hash_values(service, invalid_hash):
    service._activate_documents([{
        "id": "chunk-one", "content": "content", "metadata": {
            "file_hash": invalid_hash,
        },
    }])
    service.initialized = True

    assert service.known_file_hashes == set()
    inventory = service.get_document_inventory()
    assert len(inventory) == 1
    assert inventory[0]["identity_type"] == "chunk"


def test_document_inventory_groups_five_chunks_as_one_file(service):
    file_hash = "a" * 64
    service.initialized = True
    service.documents = [{
        "id": f"point-{index}",
        "content": f"chunk {index}",
        "metadata": {
            "filename": "06_02_A_Kashikar.pdf",
            "file_type": "PDF",
            "file_hash": file_hash,
            "document_id": "document-one",
            "chunk_id": f"chunk-{index}",
            "chunk_index": index,
            "upload_timestamp": "2026-01-01T00:00:00+00:00",
        },
    } for index in range(5)]

    inventory = service.get_document_inventory()

    assert len(inventory) == 1
    assert inventory[0]["identity_type"] == "file_hash"
    assert inventory[0]["identity"] == file_hash
    assert inventory[0]["filename"] == "06_02_A_Kashikar.pdf"
    assert inventory[0]["file_type"] == "PDF"
    assert inventory[0]["chunk_count"] == 5
    assert inventory[0]["indexing_status"] == "indexed"
    assert inventory[0]["metadata"]["upload_timestamp"] == "2026-01-01T00:00:00+00:00"
    assert "chunk_id" not in inventory[0]["metadata"]


def test_document_inventory_keeps_same_filename_with_distinct_hashes_separate(service):
    service.initialized = True
    service.documents = [
        {"id": "one", "content": "one", "metadata": {
            "filename": "same.pdf", "file_hash": "a" * 64,
        }},
        {"id": "two", "content": "two", "metadata": {
            "filename": "same.pdf", "file_hash": "b" * 64,
        }},
    ]

    inventory = service.get_document_inventory()

    assert len(inventory) == 2
    assert {record["identity"] for record in inventory} == {"a" * 64, "b" * 64}
    assert {record["filename"] for record in inventory} == {"same.pdf"}


def test_document_inventory_falls_back_to_document_id(service):
    service.initialized = True
    service.documents = [
        {"id": f"point-{index}", "content": "text", "metadata": {
            "filename": "legacy.pdf", "file_hash": "not-a-hash",
            "document_id": "legacy-document", "chunk_id": f"chunk-{index}",
        }}
        for index in range(2)
    ]

    inventory = service.get_document_inventory()

    assert len(inventory) == 1
    assert inventory[0]["identity_type"] == "document_id"
    assert inventory[0]["identity"] == "legacy-document"
    assert inventory[0]["chunk_count"] == 2


def test_document_inventory_handles_missing_and_malformed_metadata_safely(service):
    service.initialized = True
    service.documents = [
        {"id": "missing", "content": "missing metadata"},
        {"id": "string", "content": "string metadata", "metadata": "invalid"},
        {"id": "list-hash", "content": "malformed identity", "metadata": {
            "filename": None, "file_hash": [], "document_id": [],
        }},
    ]

    inventory = service.get_document_inventory()

    assert len(inventory) == 3
    assert [record["identity_type"] for record in inventory] == ["chunk"] * 3
    assert [record["chunk_count"] for record in inventory] == [1, 1, 1]
    assert all(record["filename"] is None for record in inventory)
    assert inventory[0]["metadata"] == {}
    assert inventory[1]["metadata"] == {}
    assert inventory[2]["metadata"]["file_hash"] == []


def test_dashboard_statistics_count_documents_and_chunks_from_app_snapshot(service):
    hash_one = hashlib.sha256(b"one").hexdigest()
    hash_two = hashlib.sha256(b"two").hexdigest()
    State.documents = [
        doc("c1", "one.txt", hash_one),
        doc("c2", "one.txt", hash_one),
        doc("c3", "two.pdf", hash_two),
    ]

    statistics = service.get_dashboard_statistics()

    assert statistics == {
        "collection_name": "advanced_rag_documents",
        "document_count": 2,
        "chunk_count": 3,
        "service_status": "ready",
        "supported_format_count": 4,
    }


def test_dashboard_statistics_safely_handles_malformed_documents_and_hashes(service):
    service.initialized = True
    service.documents = [
        None,
        {"id": "bad-content", "content": None, "metadata": {}},
        {"id": "bad-metadata", "content": "usable text", "metadata": "invalid"},
        {"id": "list-hash", "content": "list hash", "metadata": {
            "file_hash": ["a" * 64],
        }},
        {"id": "dict-hash", "content": "dict hash", "metadata": {
            "file_hash": {"hash": "a" * 64},
        }},
        doc("valid", "valid.txt", hashlib.sha256(b"valid stats").hexdigest()),
    ]

    statistics = service.get_dashboard_statistics()

    assert statistics["document_count"] is None
    assert statistics["chunk_count"] == 4


def test_dashboard_document_count_is_unavailable_without_file_identity(service):
    State.documents = [
        {"id": "legacy-chunk", "content": "legacy", "metadata": {}}
    ]

    statistics = service.get_dashboard_statistics()

    assert statistics["document_count"] is None
    assert statistics["chunk_count"] == 1


def test_duplicate_detection_uses_persisted_hash(service):
    content = b"same bytes"
    digest = hashlib.sha256(content).hexdigest()
    State.documents = [doc("old", "old.txt", digest)]
    service.initialize()
    result = service.ingest_upload("copy.txt", content)
    assert result["status"] == "duplicate"
    assert not service.upload_directory.exists()
    assert not any(event[0] == "embed_open" for event in State.events)


def test_rejects_unsupported_file(service):
    service.initialize()
    with pytest.raises(ValueError, match="Unsupported"):
        service.ingest_upload("payload.exe", b"content")


def test_rejects_empty_upload(service):
    service.initialize()
    with pytest.raises(ValueError, match="empty"):
        service.ingest_upload("empty.txt", b"")


def test_sanitizes_filename_and_uses_unique_upload_directory(service):
    service.initialize()
    result = service.ingest_upload(r"..\..\bad:name?.TXT", b"new bytes")
    path = Path(result["path"])
    assert result["status"] == "indexed"
    assert path.name == "bad_name_.txt"
    assert path.parent.parent == service.upload_directory
    assert path.read_bytes() == b"new bytes"


def test_upload_size_limit(service, tmp_path):
    limited = ApplicationService(
        upload_directory=tmp_path / "limit",
        max_upload_size_bytes=3,
        recovery_journal_path=tmp_path / "limit-journal.json"
    )
    limited.initialize()
    with pytest.raises(ValueError, match="size limit"):
        limited.ingest_upload("large.txt", b"four")


@pytest.mark.parametrize("uploads, expected", [
    ([{"name": "large.txt", "size": 4}], "per-file size limit"),
    ([{"name": "one.txt", "size": 3}, {"name": "two.txt", "size": 3}], "aggregate size limit"),
    ([{"name": f"{i}.txt", "size": 1} for i in range(3)], "maximum is 2"),
])
def test_invalid_upload_batch_is_rejected_before_initialization_or_ingestion(
    tmp_path, uploads, expected
):
    State.events = []
    limited = ApplicationService(
        upload_directory=tmp_path / "batch-uploads",
        recovery_journal_path=tmp_path / "batch-journal.json",
        max_upload_size_bytes=3,
        max_upload_files=2,
        max_aggregate_upload_size_bytes=5,
    )
    with pytest.raises(ValueError, match=expected):
        limited.ingest_upload_batch(uploads)
    assert limited.initialized is False
    assert not limited.upload_directory.exists()
    assert State.events == []


def test_upload_batch_preflight_does_not_read_buffers_until_validated(service):
    class UnreadableUpload:
        name = "too-large.txt"
        size = service.max_upload_size_bytes + 1

        def getvalue(self):
            raise AssertionError("preflight must not read file bytes")

    with pytest.raises(ValueError, match="per-file size limit"):
        service.ingest_upload_batch([UnreadableUpload()])
    assert not service.upload_directory.exists()


def test_valid_batch_preserves_ingestion_and_duplicate_detection(service):
    results = service.ingest_upload_batch([
        ("first.txt", b"same content"),
        ("duplicate.txt", b"same content"),
    ])
    assert [result["status"] for result in results] == ["indexed", "duplicate"]
    assert len(State.documents) == 1
    assert service.known_file_hashes == {results[0]["file_hash"]}


def test_success_indexes_and_rebuilds_bm25_from_complete_collection(service):
    old = doc("old", "old.txt", "old-hash")
    State.documents = [old]
    service.initialize()
    result = service.ingest_upload("new.txt", b"new bytes")
    assert result["status"] == "indexed"
    assert result["chunks_indexed"] == 1
    assert len(service.rag_pipeline.documents) == 2
    assert service.known_file_hashes == {result["file_hash"]}
    assert "old-hash" not in service.known_file_hashes
    assert State.journal_seen_before_index is True
    journal = json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )
    assert journal["entries"] == []
    refreshed_snapshot = State.rag_journal_snapshots[-1]
    assert refreshed_snapshot["entries"][0]["file_hash"] == result["file_hash"]
    assert refreshed_snapshot["entries"][0]["operation_status"] == "indexing"


def test_qdrant_lifecycle_and_refresh_order(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    State.events.clear()
    service.ingest_upload("new.txt", b"new bytes")
    names = [e[0] for e in State.events]
    assert names.index("rag_close") < names.index("embed_open")
    assert names.index("embed_close") < names.index("rag_open")
    assert State.active == 1


def test_close_is_safe_when_called_repeatedly(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()

    service.close()
    service.close()

    assert [event for event in State.events if event[0] == "rag_close"] == [
        ("rag_close",)
    ]
    assert service.rag_pipeline is None
    assert service.initialized is False
    assert State.active == 0


def test_close_retains_pipeline_after_failure_and_retries_cleanup(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    pipeline = service.rag_pipeline
    close_attempts = []

    def fail_once_then_close():
        close_attempts.append("close")
        if len(close_attempts) == 1:
            raise RuntimeError("pipeline close failed")
        State.events.append(("rag_close",))
        State.active -= 1

    pipeline.close = fail_once_then_close

    with pytest.raises(ApplicationServiceDegradedError, match="close"):
        service.close()

    assert service.rag_pipeline is pipeline
    assert service.degraded is True
    assert service.initialized is True

    service.close()

    assert close_attempts == ["close", "close"]
    assert service.rag_pipeline is None
    assert service.initialized is False
    assert State.active == 0


def test_reinitialize_retries_pipeline_cleanup_before_opening_replacement_store(
    service,
):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    pipeline = service.rag_pipeline
    attempts = []

    def fail_once_then_close():
        attempts.append("close")
        if len(attempts) == 1:
            raise RuntimeError("pipeline close failed")
        State.events.append(("rag_close",))
        State.active -= 1

    pipeline.close = fail_once_then_close
    with pytest.raises(ApplicationServiceDegradedError):
        service.close()
    State.events.clear()

    service.initialize()

    names = [event[0] for event in State.events]
    assert names.index("rag_close") < names.index("store_open")
    assert names.index("store_close") < names.index("rag_open")
    assert attempts == ["close", "close"]
    assert service.rag_pipeline is not pipeline
    assert service.initialized is True
    assert service.degraded is False
    assert State.active == 1


def test_same_filename_with_different_content_does_not_overwrite(service):
    service.initialize()
    first = service.ingest_upload("notes.txt", b"first version")
    second = service.ingest_upload("notes.txt", b"second version")

    assert first["status"] == second["status"] == "indexed"
    assert first["path"] != second["path"]
    assert Path(first["path"]).read_bytes() == b"first version"
    assert Path(second["path"]).read_bytes() == b"second version"


def test_rolls_back_index_failure_and_restores_old_pipeline(service):
    old = doc("old", "old.txt", "old-hash")
    State.documents = [old]
    service.initialize()
    State.fail_index = True
    result = service.ingest_upload("new.txt", b"failing bytes")
    assert result["status"] == "failed"
    assert result["rolled_back"] is True
    assert not service.degraded
    assert State.documents == [old]
    assert service.rag_pipeline.documents == [old]
    assert json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"] == []


def test_rollback_failure_marks_service_degraded(service):
    service.initialize()
    State.fail_index = State.fail_delete = True
    result = service.ingest_upload("new.txt", b"failing bytes")
    assert result["degraded"] is True
    assert service.degraded
    assert service.rag_pipeline is None
    assert len(json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"]) == 1
    with pytest.raises(ApplicationServiceDegradedError):
        service.answer("question")


def test_embedding_client_cleanup_failure_marks_service_degraded(service):
    service.initialize()
    State.fail_embedding_close = True

    result = service.ingest_upload("new.txt", b"new bytes")

    assert result["status"] == "failed"
    assert result["degraded"] is True
    assert service.degraded is True
    assert service.rag_pipeline is None
    assert len(json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"]) == 1


def test_query_before_and_after_ingestion(service):
    service.initialize()
    assert service.answer("question")["retrieved_chunks"] == 0
    service.ingest_upload("new.txt", b"new bytes")
    assert service.answer("question")["answer"] == "mock answer"


def test_forwards_reranking_limit_and_metadata_filter(service):
    State.documents = [doc("old", "old.txt", "hash")]
    service.initialize()
    service.answer("question", rerank=True, limit=3, metadata_filter={"tag": "x"})
    assert service.rag_pipeline.ask_kwargs == {
        "question": "question", "limit": 3,
        "metadata_filter": {"tag": "x"}, "rerank": True
    }


def test_benchmark_lifecycle_suspends_and_restores_pipeline(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    original = service.rag_pipeline

    with service.benchmark_execution():
        assert service.rag_pipeline is None
        assert State.active == 0

    assert service.rag_pipeline is not original
    assert service.initialized is True
    assert service.degraded is False
    assert State.active == 1


def test_benchmark_client_opens_after_application_close_and_closes_before_restore(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    State.events.clear()

    class BenchmarkClient:
        def __init__(self):
            assert State.active == 0
            State.events.append(("benchmark_client_open",))
            State.active += 1

        def close(self):
            State.events.append(("benchmark_client_close",))
            State.active -= 1

    with service.benchmark_execution():
        benchmark_client = BenchmarkClient()
        benchmark_client.close()

    event_names = [event[0] for event in State.events]
    assert event_names.index("rag_close") < event_names.index("benchmark_client_open")
    assert event_names.index("benchmark_client_close") < event_names.index("rag_open")
    assert State.active == 1


def test_benchmark_lifecycle_restores_after_benchmark_failure(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    failure = RuntimeError("benchmark failed")

    with pytest.raises(RuntimeError) as raised:
        with service.benchmark_execution():
            raise failure

    assert raised.value is failure
    assert service.rag_pipeline is not None
    assert service.degraded is False


@pytest.mark.parametrize("operation", ["answer", "ingest_upload"])
def test_application_operation_waits_until_benchmark_finishes(service, operation):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    benchmark_entered = threading.Event()
    allow_benchmark_to_finish = threading.Event()
    operation_finished = threading.Event()

    def run_benchmark():
        with service.benchmark_execution():
            benchmark_entered.set()
            assert allow_benchmark_to_finish.wait(timeout=5)

    def run_operation():
        if operation == "answer":
            service.answer("question")
        else:
            service.ingest_upload("new.txt", b"new content")
        operation_finished.set()

    benchmark_thread = threading.Thread(target=run_benchmark)
    benchmark_thread.start()
    assert benchmark_entered.wait(timeout=5)
    operation_thread = threading.Thread(target=run_operation)
    operation_thread.start()
    time.sleep(0.05)
    assert not operation_finished.is_set()
    allow_benchmark_to_finish.set()
    benchmark_thread.join(timeout=5)
    operation_thread.join(timeout=5)
    assert not benchmark_thread.is_alive()
    assert not operation_thread.is_alive()
    assert operation_finished.is_set()


def test_benchmark_lifecycle_keeps_uninitialized_service_uninitialized(service):
    with service.benchmark_execution():
        assert service.initialized is False
        assert service.rag_pipeline is None
    assert service.initialized is False
    assert service.rag_pipeline is None


def test_benchmark_pipeline_close_failure_marks_service_degraded(service):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    service.rag_pipeline.close = lambda: (_ for _ in ()).throw(
        RuntimeError("pipeline close failed")
    )

    with pytest.raises(ApplicationServiceDegradedError, match="close"):
        with service.benchmark_execution():
            pytest.fail("benchmark must not start after close failure")

    with pytest.raises(ApplicationServiceDegradedError):
        service.answer("question")


def test_benchmark_restoration_failure_marks_service_degraded(service, monkeypatch):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    monkeypatch.setattr(
        service, "_activate_documents",
        lambda documents: (_ for _ in ()).throw(RuntimeError("restore failed"))
    )

    with pytest.raises(ApplicationServiceDegradedError, match="restore"):
        with service.benchmark_execution():
            pass

    assert service.degraded is True
    assert "restore failed" in service.degraded_reason
    with pytest.raises(ApplicationServiceDegradedError):
        service.answer("question")


def test_benchmark_lock_is_released_after_restoration_failure(service, monkeypatch):
    State.documents = [doc("old", "old.txt", "old-hash")]
    service.initialize()
    monkeypatch.setattr(
        service, "_activate_documents",
        lambda documents: (_ for _ in ()).throw(RuntimeError("restore failed"))
    )

    with pytest.raises(ApplicationServiceDegradedError):
        with service.benchmark_execution():
            pass

    acquired = threading.Event()

    def acquire_from_another_thread():
        with service._lock:
            acquired.set()

    thread = threading.Thread(target=acquire_from_another_thread)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert acquired.is_set()


def test_vector_store_deletion_is_exact_and_collection_scoped():
    class Client:
        def delete(self, **kwargs):
            self.kwargs = kwargs
            return "ok"
    store = VectorStore.__new__(VectorStore)
    store.collection_name = "advanced_rag_documents"
    store.client = Client()
    assert store.delete_by_file_hash("sha") == "ok"
    args = store.client.kwargs
    assert args["collection_name"] == "advanced_rag_documents"
    condition = args["points_selector"].filter.must[0]
    assert condition.key == "metadata.file_hash"
    assert condition.match.value == "sha"
    assert args["wait"] is True


def test_vector_store_rejects_empty_file_hash():
    store = VectorStore.__new__(VectorStore)
    with pytest.raises(ValueError, match="file_hash"):
        store.delete_by_file_hash("")


def test_vector_store_normalizes_malformed_scrolled_payloads_safely():
    class Client:
        def scroll(self, **kwargs):
            return ([
                SimpleNamespace(
                    id="valid-point",
                    payload={
                        "content": "valid content",
                        "metadata": {
                            "file_hash": "A" * 64,
                            "document_id": "legacy-document",
                            "chunk_id": [],
                        },
                    },
                ),
                SimpleNamespace(
                    id="metadata-string",
                    payload={"content": "still loadable", "metadata": "invalid"},
                ),
                SimpleNamespace(id="bad-content", payload={"content": None}),
                SimpleNamespace(id=None, payload={"content": "missing point id"}),
                None,
            ], None)

    store = VectorStore.__new__(VectorStore)
    store.collection_name = "test_collection"
    store.client = Client()

    documents = store.get_all_documents()

    assert [document["id"] for document in documents] == [
        "valid-point", "metadata-string",
    ]
    assert documents[0]["metadata"] == {
        "file_hash": "a" * 64,
        "document_id": "legacy-document",
        "chunk_id": "valid-point",
    }
    assert documents[1]["metadata"] == {"chunk_id": "metadata-string"}


def test_vector_store_accepts_matching_existing_collection_configuration(monkeypatch):
    expected_size = QDRANT_CONFIG["vector_size"]
    events = []

    class Client:
        def collection_exists(self, collection_name):
            return True

        def get_collection(self, collection_name):
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
                vectors=SimpleNamespace(
                    size=expected_size,
                    distance=vector_store_module.models.Distance[
                        QDRANT_CONFIG["distance_metric"].upper()
                    ],
                )
            )))

        def create_collection(self, **kwargs):
            events.append("created")

        def delete_collection(self, collection_name):
            events.append("deleted")

        def close(self):
            events.append("closed")

    monkeypatch.setattr(vector_store_module, "QdrantClient", lambda **kwargs: Client())
    store = VectorStore(collection_name="existing_collection")
    store.close()

    assert events == ["closed"]


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        (
            SimpleNamespace(size=1, distance=vector_store_module.models.Distance.COSINE),
            "vector size",
        ),
        (
            SimpleNamespace(
                size=QDRANT_CONFIG["vector_size"],
                distance=vector_store_module.models.Distance.DOT,
            ),
            "distance",
        ),
        (
            {"dense": SimpleNamespace(
                size=QDRANT_CONFIG["vector_size"],
                distance=vector_store_module.models.Distance.COSINE,
            )},
            "named vectors",
        ),
    ],
)
def test_vector_store_rejects_incompatible_existing_collection_without_mutation(
    monkeypatch, vectors, message
):
    events = []

    class Client:
        def collection_exists(self, collection_name):
            return True

        def get_collection(self, collection_name):
            return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(
                vectors=vectors
            )))

        def create_collection(self, **kwargs):
            events.append("created")

        def delete_collection(self, collection_name):
            events.append("deleted")

        def close(self):
            events.append("closed")

    monkeypatch.setattr(vector_store_module, "QdrantClient", lambda **kwargs: Client())
    with pytest.raises(ValueError, match=message):
        VectorStore(collection_name="existing_collection", recreate=True)

    assert events == ["closed"]


def test_rag_pipeline_includes_optional_rerank_score():
    from types import SimpleNamespace

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.retriever = SimpleNamespace(search=lambda **kwargs: [{
        "id": "chunk-1", "content": "context text",
        "metadata": {"filename": "source.txt"},
        "score": 0.25, "rerank_score": 0.91
    }])
    pipeline.context_builder = SimpleNamespace(build_context=lambda docs: {
        "context": "source context",
        "sources": [{"filename": "source.txt", "page_number": None}],
        "retrieved_contexts": ["context text"], "chunks_used": 1
    })
    pipeline.generation_engine = SimpleNamespace(generate=lambda **kwargs: {
        "answer": "answer [Source: source.txt]", "model": "mock", "usage": {}
    })
    pipeline.citation_manager = SimpleNamespace(validate_citations=lambda **kwargs: {
        "answer": kwargs["answer"],
        "verified_citations": kwargs["sources"], "invalid_citations": []
    })

    result = pipeline.ask("question", rerank=True)

    assert result["retrieved_chunks_details"][0]["score"] == 0.25
    assert result["retrieved_chunks_details"][0]["rerank_score"] == 0.91


@pytest.mark.parametrize("failure_stage", ["collection_check", "collection_create"])
def test_vector_store_closes_client_and_preserves_init_error(
    monkeypatch, failure_stage
):
    original_error = RuntimeError(failure_stage)
    cleanup_error = RuntimeError("secondary close error")

    class Client:
        closed = False

        def collection_exists(self, collection_name):
            if failure_stage == "collection_check":
                raise original_error
            return False

        def create_collection(self, **kwargs):
            raise original_error

        def close(self):
            self.closed = True
            raise cleanup_error

    client = Client()
    monkeypatch.setattr(vector_store_module, "QdrantClient", lambda **kwargs: client)

    with pytest.raises(RuntimeError) as raised:
        vector_store_module.VectorStore(collection_name="test_collection")

    assert raised.value is original_error
    assert raised.value.__cause__ is cleanup_error
    assert client.closed is True


def test_rag_pipeline_closes_retriever_and_preserves_later_init_error(
    monkeypatch
):
    original_error = RuntimeError("generation init failed")

    class Retriever:
        closed = False

        def __init__(self, documents, collection_name=None):
            pass

        def close(self):
            self.closed = True
            raise RuntimeError("secondary retriever close error")

    retriever = Retriever([], None)
    monkeypatch.setattr(
        rag_pipeline_module, "HybridRetriever", lambda *args, **kwargs: retriever
    )
    monkeypatch.setattr(rag_pipeline_module, "ContextBuilder", lambda: object())
    monkeypatch.setattr(
        rag_pipeline_module,
        "GenerationEngine",
        lambda: (_ for _ in ()).throw(original_error)
    )

    with pytest.raises(RuntimeError) as raised:
        rag_pipeline_module.RAGPipeline(documents=[{"content": "x"}])

    assert raised.value is original_error
    assert retriever.closed is True


def make_journal_entry(file_hash, filename="pending.txt"):
    return {
        "file_hash": file_hash,
        "upload_filename": filename,
        "upload_path": f"data/uploads/{file_hash}/{filename}",
        "operation_status": "pending"
    }


def write_journal(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": 1, "entries": entries}),
        encoding="utf-8"
    )


def test_missing_and_empty_recovery_journals_are_safe(service):
    assert service._load_recovery_entries() == []
    service.recovery_journal_path.parent.mkdir(parents=True, exist_ok=True)
    service.recovery_journal_path.write_text("  \n", encoding="utf-8")
    assert service._load_recovery_entries() == []


def test_journal_is_atomically_written_and_temp_file_removed(service):
    digest = hashlib.sha256(b"pending").hexdigest()
    entry = make_journal_entry(digest)

    service._write_recovery_entries([entry])

    payload = json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )
    assert payload == {"version": 1, "entries": [entry]}
    assert list(service.recovery_journal_path.parent.glob(
        "indexing_recovery.json.*.tmp"
    )) == []


def test_startup_recovers_pending_entry_before_building_rag(service):
    orphan_hash = hashlib.sha256(b"orphan").hexdigest()
    State.documents = [
        doc("partial", "pending.txt", orphan_hash),
        doc("keep", "keep.txt", "existing-hash")
    ]
    write_journal(service.recovery_journal_path, [
        make_journal_entry(orphan_hash)
    ])

    service.initialize()

    names = [event[0] for event in State.events]
    assert names.index("delete") < names.index("rag_open")
    assert [item["id"] for item in service.documents] == ["keep"]
    assert json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"] == []


def test_multiple_pending_entries_keep_only_unrecovered_entry(service):
    hash_a = hashlib.sha256(b"orphan a").hexdigest()
    hash_b = hashlib.sha256(b"orphan b").hexdigest()
    State.documents = [
        doc("partial-a", "a.txt", hash_a),
        doc("partial-b", "b.txt", hash_b)
    ]
    State.fail_delete_hashes = {hash_b}
    write_journal(service.recovery_journal_path, [
        make_journal_entry(hash_a, "a.txt"),
        make_journal_entry(hash_b, "b.txt")
    ])

    with pytest.raises(ApplicationServiceError):
        service.initialize()

    remaining_entries = json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"]
    assert [entry["file_hash"] for entry in remaining_entries] == [hash_b]
    assert [item["id"] for item in State.documents] == ["partial-b"]
    assert service.degraded is True
    assert service.rag_pipeline is None
    assert State.active == 0


def test_recovery_cleanup_failure_retains_entry_and_blocks_pipeline(service):
    orphan_hash = hashlib.sha256(b"orphan").hexdigest()
    State.fail_delete_hashes = {orphan_hash}
    entry = make_journal_entry(orphan_hash)
    write_journal(service.recovery_journal_path, [entry])

    with pytest.raises(ApplicationServiceError):
        service.initialize()

    assert json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"] == [entry]
    assert service.degraded is True
    assert service.rag_pipeline is None
    assert not any(event[0] == "rag_open" for event in State.events)
    assert State.active == 0


def test_recovery_client_close_failure_retains_journal_entry(service):
    orphan_hash = hashlib.sha256(b"orphan close").hexdigest()
    entry = make_journal_entry(orphan_hash)
    write_journal(service.recovery_journal_path, [entry])
    State.fail_store_close = True

    with pytest.raises(ApplicationServiceError):
        service.initialize()

    assert json.loads(
        service.recovery_journal_path.read_text(encoding="utf-8")
    )["entries"] == [entry]
    assert service.degraded is True
    assert service.rag_pipeline is None
    assert not any(event[0] == "rag_open" for event in State.events)


def test_corrupted_journal_degrades_without_opening_qdrant(service):
    service.recovery_journal_path.parent.mkdir(parents=True, exist_ok=True)
    service.recovery_journal_path.write_text("{invalid", encoding="utf-8")

    with pytest.raises(ApplicationServiceError, match="corrupted"):
        service.initialize()

    assert service.degraded is True
    assert "corrupted" in service.degraded_reason
    assert not any(event[0] == "store_open" for event in State.events)
    assert State.active == 0


def test_reinitialization_detects_hash_persisted_after_success(service, tmp_path):
    content = b"indexed content"
    first = service.ingest_upload("saved.txt", content)
    assert first["status"] == "indexed"
    service.close()

    restarted = ApplicationService(
        upload_directory=service.upload_directory,
        recovery_journal_path=service.recovery_journal_path
    )
    restarted.initialize()
    result = restarted.ingest_upload("copy.txt", content)

    assert result["status"] == "duplicate"
    assert not any(event[0] == "embed_open" for event in State.events[4:])


def test_oversized_bytearray_is_rejected_before_bytes_conversion(service):
    class NoCopyBytearray(bytearray):
        def __bytes__(self):
            raise AssertionError("content was copied before size rejection")

    limited = ApplicationService(
        upload_directory=service.upload_directory,
        max_upload_size_bytes=2,
        recovery_journal_path=service.recovery_journal_path
    )
    with pytest.raises(ValueError, match="size limit"):
        limited._validate_upload("large.txt", NoCopyBytearray(b"large"))
