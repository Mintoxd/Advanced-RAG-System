import hashlib
import json
from types import SimpleNamespace

import pytest
from qdrant_client import models

from configs.benchmark_sources import BENCHMARK_SOURCES
from scripts import prepare_benchmark_corpus as prepare
from scripts.verify_benchmark_corpus import verify_manifest
from src.evaluation.benchmark_collection_lifecycle import (
    APPLICATION_COLLECTION,
    BACKUP_PREFIX,
    BENCHMARK_COLLECTION,
    STAGING_PREFIX,
    BenchmarkCollectionError,
    BenchmarkPromotionRecoveryError,
    cleanup_staging_collection,
    promote_staging_collection,
)


class FakeQdrant:
    def __init__(self):
        self.vectors = models.VectorParams(size=3072, distance=models.Distance.COSINE)
        self.collections = {}
        self.fail_active_create_once = False
        self.fail_stage_delete = False

    def add(self, name, points):
        self.collections[name] = {"vectors": self.vectors, "points": list(points)}

    def collection_exists(self, name):
        return name in self.collections

    def get_collection(self, name):
        collection = self.collections[name]
        return SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=collection["vectors"])))

    def count(self, name, exact=True):
        return SimpleNamespace(count=len(self.collections[name]["points"]))

    def scroll(self, collection_name, limit, offset=None, with_payload=True, with_vectors=False):
        points = self.collections[collection_name]["points"]
        start = int(offset or 0)
        end = min(start + limit, len(points))
        return points[start:end], (end if end < len(points) else None)

    def create_collection(self, collection_name, vectors_config, init_from=None):
        if collection_name == BENCHMARK_COLLECTION and self.fail_active_create_once:
            self.fail_active_create_once = False
            raise RuntimeError("simulated promotion failure")
        points = [] if init_from is None else list(self.collections[init_from]["points"])
        self.collections[collection_name] = {"vectors": vectors_config, "points": points}
        return True

    def delete_collection(self, name):
        if name.startswith(STAGING_PREFIX) and self.fail_stage_delete:
            raise RuntimeError("simulated staging cleanup failure")
        del self.collections[name]
        return True


def staged_points():
    return [
        SimpleNamespace(id="new-1", payload={
            "content": "new benchmark text one",
            "metadata": {"chunk_id": "new-1", "source_id": "SRC_A"},
        }),
        SimpleNamespace(id="new-2", payload={
            "content": "new benchmark text two",
            "metadata": {"chunk_id": "new-2", "source_id": "SRC_B"},
        }),
    ]


def expected_chunks():
    return [
        {"content": "new benchmark text one", "metadata": {"chunk_id": "new-1", "source_id": "SRC_A"}},
        {"content": "new benchmark text two", "metadata": {"chunk_id": "new-2", "source_id": "SRC_B"}},
    ]


def fake_client_with_active_and_stage():
    client = FakeQdrant()
    old = SimpleNamespace(id="old-1", payload={
        "content": "previous valid benchmark",
        "metadata": {"chunk_id": "old-1", "source_id": "SRC_OLD"},
    })
    client.add(BENCHMARK_COLLECTION, [old])
    client.add(APPLICATION_COLLECTION, [SimpleNamespace(id="app-1", payload={"metadata": {}})])
    client.add(f"{STAGING_PREFIX}run1", staged_points())
    return client


def test_invalid_manifest_is_rejected_before_ingestion_or_qdrant(monkeypatch):
    def reject_manifest():
        raise ValueError("bad manifest")

    monkeypatch.setattr(prepare, "verify_manifest", reject_manifest)
    monkeypatch.setattr(
        prepare, "IngestionPipeline",
        lambda: (_ for _ in ()).throw(AssertionError("ingestion started")),
    )
    monkeypatch.setattr(
        prepare, "QdrantClient",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("Qdrant opened")),
    )
    with pytest.raises(ValueError, match="bad manifest"):
        prepare.main()


def test_staging_pipeline_closes_after_successful_indexing(monkeypatch):
    events = []

    class Pipeline:
        def __init__(self, collection_name):
            events.append(("open", collection_name))

        def index_chunks(self, chunks):
            return len(chunks)

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(prepare, "EmbeddingPipeline", Pipeline)
    chunks = expected_chunks()

    assert prepare._index_staging_chunks(chunks, f"{STAGING_PREFIX}run") == len(chunks)
    assert events == [("open", f"{STAGING_PREFIX}run"), ("close",)]


def test_staging_pipeline_closes_after_indexing_failure(monkeypatch):
    operation_error = RuntimeError("index failed")
    events = []

    class Pipeline:
        def __init__(self, collection_name):
            pass

        def index_chunks(self, chunks):
            raise operation_error

        def close(self):
            events.append(("close",))

    monkeypatch.setattr(prepare, "EmbeddingPipeline", Pipeline)

    with pytest.raises(RuntimeError) as raised:
        prepare._index_staging_chunks(expected_chunks(), f"{STAGING_PREFIX}run")

    assert raised.value is operation_error
    assert events == [("close",)]


def test_staging_pipeline_close_failure_is_reported(monkeypatch):
    close_error = RuntimeError("pipeline close failed")

    class Pipeline:
        def __init__(self, collection_name):
            pass

        def index_chunks(self, chunks):
            return len(chunks)

        def close(self):
            raise close_error

    monkeypatch.setattr(prepare, "EmbeddingPipeline", Pipeline)

    with pytest.raises(RuntimeError) as raised:
        prepare._index_staging_chunks(expected_chunks(), f"{STAGING_PREFIX}run")

    assert raised.value is close_error


def _patch_failed_staging_run(monkeypatch, tmp_path, client_factory, operation_error):
    from configs.qdrant_config import QDRANT_CONFIG

    filename = next(iter(BENCHMARK_SOURCES))
    monkeypatch.setattr(prepare, "validate_source_files", lambda: [filename])

    class Ingestion:
        def process_file(self, path):
            return {"status": "success", "documents": [{
                "content": "isolated test content",
                "metadata": {"filename": filename},
            }]}

    class Chunker:
        def __init__(self, strategy):
            assert strategy == "recursive"

        def process_documents(self, documents):
            return [{"content": documents[0]["content"], "metadata": {
                **documents[0]["metadata"], "chunk_id": "isolated-test-chunk",
            }}]

    monkeypatch.setattr(prepare, "IngestionPipeline", Ingestion)
    monkeypatch.setattr(prepare, "ChunkingPipeline", Chunker)
    monkeypatch.setattr(prepare, "build_source_mapping", lambda chunks: {
        "isolated-source": {"filename": filename, "chunk_count": 1},
    })
    monkeypatch.setattr(prepare, "build_retrieval_ground_truth", lambda: [])
    monkeypatch.setattr(
        prepare, "_index_staging_chunks",
        lambda chunks, staging_name: (_ for _ in ()).throw(operation_error),
    )
    monkeypatch.setattr(prepare, "QdrantClient", client_factory)
    monkeypatch.setitem(QDRANT_CONFIG, "storage_path", str(tmp_path))


def test_corpus_fallback_cleanup_client_deletes_stage_and_closes(monkeypatch, tmp_path):
    operation_error = RuntimeError("staging index failed")
    events = []

    class CleanupClient:
        def __init__(self, path):
            assert path == str(tmp_path)
            events.append(("client_open",))

        def collection_exists(self, collection_name):
            assert collection_name.startswith(STAGING_PREFIX)
            return True

        def delete_collection(self, collection_name):
            assert collection_name.startswith(STAGING_PREFIX)
            events.append(("stage_deleted",))
            return True

        def close(self):
            events.append(("client_closed",))

    _patch_failed_staging_run(
        monkeypatch, tmp_path, CleanupClient, operation_error
    )

    with pytest.raises(RuntimeError) as raised:
        prepare.main()

    assert raised.value is operation_error
    assert events == [("client_open",), ("stage_deleted",), ("client_closed",)]


def test_corpus_fallback_preserves_stage_deletion_and_client_close_failures(
    monkeypatch, tmp_path
):
    operation_error = RuntimeError("staging index failed")
    delete_error = RuntimeError("staging deletion failed")
    close_error = RuntimeError("cleanup client close failed")

    class CleanupClient:
        def __init__(self, path):
            assert path == str(tmp_path)

        def collection_exists(self, collection_name):
            assert collection_name.startswith(STAGING_PREFIX)
            return True

        def delete_collection(self, collection_name):
            assert collection_name.startswith(STAGING_PREFIX)
            raise delete_error

        def close(self):
            raise close_error

    _patch_failed_staging_run(
        monkeypatch, tmp_path, CleanupClient, operation_error
    )

    with pytest.raises(RuntimeError) as raised:
        prepare.main()

    assert raised.value is operation_error
    cleanup_group = raised.value.__cause__
    assert isinstance(cleanup_group, BaseExceptionGroup)
    assert len(cleanup_group.exceptions) == 2
    assert isinstance(cleanup_group.exceptions[0], BenchmarkCollectionError)
    assert cleanup_group.exceptions[0].__cause__ is delete_error
    assert cleanup_group.exceptions[1] is close_error


def test_manifest_validation_checks_expected_inventory_and_hashes(tmp_path):
    corpus = tmp_path / "data" / "raw" / "benchmark_corpus"
    corpus.mkdir(parents=True)
    entries = []
    for filename in BENCHMARK_SOURCES:
        content = filename.encode("utf-8")
        (corpus / filename).write_bytes(content)
        entries.append({"filename": filename, "sha256": hashlib.sha256(content).hexdigest()})
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "corpus_directory": "data/raw/benchmark_corpus", "files": entries,
    }), encoding="utf-8")

    assert len(verify_manifest(manifest_path, tmp_path)) == len(BENCHMARK_SOURCES)
    entries[0]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps({
        "corpus_directory": "data/raw/benchmark_corpus", "files": entries,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_manifest(manifest_path, tmp_path)


def test_staging_validation_failure_does_not_touch_active_or_application():
    client = fake_client_with_active_and_stage()
    client.collections[f"{STAGING_PREFIX}run1"]["points"].pop()
    old_active = list(client.collections[BENCHMARK_COLLECTION]["points"])
    old_application = list(client.collections[APPLICATION_COLLECTION]["points"])

    with pytest.raises(BenchmarkCollectionError, match="contains 1 points"):
        promote_staging_collection(client, f"{STAGING_PREFIX}run1", expected_chunks())

    assert client.collections[BENCHMARK_COLLECTION]["points"] == old_active
    assert client.collections[APPLICATION_COLLECTION]["points"] == old_application


def test_promotion_failure_restores_previous_active_collection():
    client = fake_client_with_active_and_stage()
    old_active = list(client.collections[BENCHMARK_COLLECTION]["points"])
    old_application = list(client.collections[APPLICATION_COLLECTION]["points"])
    client.fail_active_create_once = True

    with pytest.raises(BenchmarkCollectionError, match="was restored"):
        promote_staging_collection(client, f"{STAGING_PREFIX}run1", expected_chunks())

    assert client.collections[BENCHMARK_COLLECTION]["points"] == old_active
    assert client.collections[APPLICATION_COLLECTION]["points"] == old_application
    assert not any(name.startswith(BACKUP_PREFIX) for name in client.collections)


def test_successful_promotion_keeps_schema_and_never_touches_application():
    client = fake_client_with_active_and_stage()
    application_before = list(client.collections[APPLICATION_COLLECTION]["points"])

    result = promote_staging_collection(
        client, f"{STAGING_PREFIX}run1", expected_chunks()
    )

    assert result == {"collection_name": BENCHMARK_COLLECTION, "point_count": 2}
    assert [p.id for p in client.collections[BENCHMARK_COLLECTION]["points"]] == ["new-1", "new-2"]
    assert client.collections[BENCHMARK_COLLECTION]["vectors"].size == 3072
    assert client.collections[APPLICATION_COLLECTION]["points"] == application_before


def test_restoration_failure_reports_retained_backup_and_cleanup_failure():
    client = fake_client_with_active_and_stage()
    client.fail_stage_delete = True
    original_create = client.create_collection
    active_calls = {"count": 0}

    def fail_both_active_creates(*args, **kwargs):
        if kwargs["collection_name"] == BENCHMARK_COLLECTION:
            active_calls["count"] += 1
            if active_calls["count"] <= 2:
                raise RuntimeError("active create blocked")
        return original_create(*args, **kwargs)

    client.create_collection = fail_both_active_creates
    with pytest.raises(BenchmarkPromotionRecoveryError, match="backup retained"):
        promote_staging_collection(client, f"{STAGING_PREFIX}run1", expected_chunks())

    with pytest.raises(BenchmarkCollectionError, match="cleanup failure"):
        cleanup_staging_collection(client, f"{STAGING_PREFIX}run1")
    assert any(name.startswith(BACKUP_PREFIX) for name in client.collections)
