import json
from types import SimpleNamespace

import pytest

from configs.embedding_config import EMBEDDING_CONFIG
from configs.generation_config import GENERATION_CONFIG
from configs.qdrant_config import QDRANT_CONFIG
from configs.runtime_validation import (
    validate_embedding_config,
    validate_generation_config,
    validate_google_api_key,
)
from frontend.services.application_service import ApplicationService
from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore
import src.embeddings.vector_store as vector_store_module
import src.generation.generation_engine as generation_engine_module
import src.generation.rag_pipeline as rag_pipeline_module
import src.retrieval.dense_retriever as dense_retriever_module
import src.retrieval.hybrid_retriever as hybrid_retriever_module


@pytest.mark.parametrize("value", [None, "", "  ", "your_google_api_key", "replace_me"])
def test_api_key_preflight_rejects_missing_empty_and_placeholder_values(value):
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        validate_google_api_key(value)


def test_api_key_configuration_error_never_contains_value():
    secret = "your_google_api_key"
    with pytest.raises(ValueError) as raised:
        validate_google_api_key(secret)
    assert secret not in str(raised.value)


@pytest.mark.parametrize("config", [
    {"model": None, "dimensions": 3072, "batch_size": 100},
    {"model": "embed-model", "dimensions": 0, "batch_size": 100},
    {"model": "embed-model", "dimensions": 3072, "batch_size": True},
])
def test_embedding_configuration_values_are_validated(config):
    with pytest.raises(ValueError):
        validate_embedding_config(config)


@pytest.mark.parametrize("changes", [
    {"model": ""},
    {"temperature": float("nan")},
    {"temperature": 3},
    {"top_p": 0},
    {"max_output_tokens": 0},
])
def test_generation_configuration_values_are_validated(changes):
    config = {**GENERATION_CONFIG, **changes}
    with pytest.raises(ValueError):
        validate_generation_config(config)


def test_embedding_engine_fails_before_provider_initialization_without_key(monkeypatch):
    monkeypatch.setitem(EMBEDDING_CONFIG, "model", "test-embedding-model")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.embeddings.embedding_engine.GoogleGenerativeAIEmbeddings",
        lambda **kwargs: pytest.fail("provider must not be initialized"),
    )

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        EmbeddingEngine()


def test_generation_engine_validates_key_and_model_before_provider(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr(
        generation_engine_module,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: pytest.fail("provider must not be initialized"),
    )

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        generation_engine_module.GenerationEngine()


@pytest.mark.parametrize(("key", "value"), [
    ("max_upload_files", 0),
    ("max_upload_size_bytes", True),
    ("max_aggregate_upload_size_bytes", 1),
    ("chunking_strategy", "unknown"),
    ("supported_extensions", frozenset()),
    ("upload_directory", ""),
])
def test_invalid_application_configuration_fails_during_service_construction(
    monkeypatch, tmp_path, key, value
):
    from frontend.services import application_service as service_module

    monkeypatch.setitem(service_module.APPLICATION_CONFIG, key, value)
    service_options = {
        "recovery_journal_path": tmp_path / "journal.json",
    }
    if key != "upload_directory":
        service_options["upload_directory"] = tmp_path / "uploads"

    with pytest.raises(ValueError):
        ApplicationService(**service_options)


def test_invalid_qdrant_configuration_fails_before_opening_client(monkeypatch):
    monkeypatch.setitem(QDRANT_CONFIG, "vector_size", 0)
    monkeypatch.setattr(
        vector_store_module, "QdrantClient",
        lambda **kwargs: pytest.fail("invalid config must be caught first"),
    )
    with pytest.raises(ValueError, match="vector size"):
        VectorStore(collection_name="isolated_startup_test")


def test_missing_qdrant_storage_directory_is_created_in_temporary_path(monkeypatch, tmp_path):
    storage = tmp_path / "not-created-yet" / "qdrant"
    monkeypatch.setitem(QDRANT_CONFIG, "storage_path", storage)
    monkeypatch.setitem(QDRANT_CONFIG, "collection_name", "startup_test")
    monkeypatch.setitem(QDRANT_CONFIG, "vector_size", 8)
    monkeypatch.setitem(EMBEDDING_CONFIG, "batch_size", 3)

    store = VectorStore(collection_name="startup_test")
    try:
        assert storage.is_dir()
        assert store.client.collection_exists("startup_test")
    finally:
        store.close()


def test_corrupt_temporary_qdrant_metadata_fails_without_opening_storage_client(
    monkeypatch, tmp_path
):
    storage = tmp_path / "corrupt-qdrant"
    storage.mkdir()
    (storage / "meta.json").write_text("{broken", encoding="utf-8")
    monkeypatch.setitem(QDRANT_CONFIG, "storage_path", str(storage))
    monkeypatch.setitem(QDRANT_CONFIG, "vector_size", 8)
    monkeypatch.setitem(EMBEDDING_CONFIG, "batch_size", 3)

    with pytest.raises(json.JSONDecodeError):
        VectorStore(collection_name="isolated_corrupt_test")
    assert not (storage / ".lock").exists()


def test_rag_pipeline_closes_retriever_after_component_initialization_failure(monkeypatch):
    events = []

    class Retriever:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            events.append("close")

    monkeypatch.setattr(rag_pipeline_module, "HybridRetriever", Retriever)
    monkeypatch.setattr(
        rag_pipeline_module, "ContextBuilder",
        lambda: (_ for _ in ()).throw(RuntimeError("component initialization failed")),
    )

    with pytest.raises(RuntimeError, match="component initialization failed"):
        rag_pipeline_module.RAGPipeline([{"content": "text", "metadata": {}}])
    assert events == ["close"]


def test_rag_pipeline_preserves_initialization_error_if_cleanup_also_fails(monkeypatch):
    primary = ValueError("generation setup failed")
    cleanup = RuntimeError("retriever close failed")

    class Retriever:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            raise cleanup

    monkeypatch.setattr(rag_pipeline_module, "HybridRetriever", Retriever)
    monkeypatch.setattr(rag_pipeline_module, "ContextBuilder", lambda: object())
    monkeypatch.setattr(
        rag_pipeline_module, "GenerationEngine",
        lambda: (_ for _ in ()).throw(primary),
    )

    with pytest.raises(ValueError) as raised:
        rag_pipeline_module.RAGPipeline([{"content": "text", "metadata": {}}])
    assert raised.value is primary
    assert raised.value.__cause__ is cleanup


def test_hybrid_initializes_bm25_before_opening_dense_qdrant_client(monkeypatch):
    monkeypatch.setattr(
        hybrid_retriever_module, "BM25Retriever",
        lambda docs: (_ for _ in ()).throw(ValueError("malformed indexed text")),
    )
    monkeypatch.setattr(
        hybrid_retriever_module, "DenseRetriever",
        lambda **kwargs: pytest.fail("dense storage must not open"),
    )

    with pytest.raises(ValueError, match="malformed indexed text"):
        hybrid_retriever_module.HybridRetriever([{"content": None, "metadata": {}}])


def test_dense_retriever_closes_store_when_post_store_initialization_fails(
    monkeypatch,
):
    initialization_error = RuntimeError("dense initialization failed")
    cleanup_error = RuntimeError("dense store close failed")

    class Store:
        closed = False

        def close(self):
            self.closed = True
            raise cleanup_error

    store = Store()
    monkeypatch.setattr(dense_retriever_module, "EmbeddingEngine", lambda: object())
    monkeypatch.setattr(dense_retriever_module, "VectorStore", lambda **kwargs: store)

    def fail_top_k_assignment(self, name, value):
        if name == "top_k":
            raise initialization_error
        object.__setattr__(self, name, value)

    monkeypatch.setattr(
        dense_retriever_module.DenseRetriever, "__setattr__", fail_top_k_assignment
    )

    with pytest.raises(RuntimeError) as raised:
        dense_retriever_module.DenseRetriever()

    assert raised.value is initialization_error
    assert raised.value.__cause__ is cleanup_error
    assert store.closed is True


def test_dense_retriever_validates_configuration_before_opening_store(monkeypatch):
    monkeypatch.setitem(dense_retriever_module.RETRIEVAL_CONFIG["dense"], "top_k", 0)
    monkeypatch.setattr(
        dense_retriever_module, "VectorStore",
        lambda **kwargs: pytest.fail("invalid retrieval config must be caught first"),
    )

    with pytest.raises(ValueError, match="positive integer"):
        dense_retriever_module.DenseRetriever()


def test_hybrid_retriever_closes_dense_when_later_initialization_fails(monkeypatch):
    initialization_error = RuntimeError("hybrid initialization failed")
    cleanup_error = RuntimeError("dense retriever close failed")

    class Dense:
        closed = False

        def close(self):
            self.closed = True
            raise cleanup_error

    dense = Dense()
    monkeypatch.setattr(hybrid_retriever_module, "BM25Retriever", lambda docs: object())
    monkeypatch.setattr(hybrid_retriever_module, "DenseRetriever", lambda **kwargs: dense)

    def fail_rrf_assignment(self, name, value):
        if name == "rrf":
            raise initialization_error
        object.__setattr__(self, name, value)

    monkeypatch.setattr(
        hybrid_retriever_module.HybridRetriever, "__setattr__", fail_rrf_assignment
    )

    with pytest.raises(RuntimeError) as raised:
        hybrid_retriever_module.HybridRetriever([{"content": "valid text", "metadata": {}}])

    assert raised.value is initialization_error
    assert raised.value.__cause__ is cleanup_error
    assert dense.closed is True


def test_hybrid_retriever_validates_configuration_before_opening_dense(monkeypatch):
    monkeypatch.setitem(hybrid_retriever_module.RETRIEVAL_CONFIG["hybrid"], "final_top_k", 0)
    monkeypatch.setattr(hybrid_retriever_module, "BM25Retriever", lambda docs: object())
    monkeypatch.setattr(
        hybrid_retriever_module, "DenseRetriever",
        lambda **kwargs: pytest.fail("invalid retrieval config must be caught first"),
    )

    with pytest.raises(ValueError, match="positive integer"):
        hybrid_retriever_module.HybridRetriever([{"content": "valid text", "metadata": {}}])
