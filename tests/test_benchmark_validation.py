import unittest
from types import SimpleNamespace

import qdrant_client
import pytest

from src.evaluation.benchmark_validation import validate_source_inventory


EXPECTED = {"alpha.pdf", "beta.pdf"}


def documents(*filenames):
    return [
        {"content": "text", "metadata": {"filename": filename}}
        for filename in filenames
    ]


class BenchmarkValidationTests(unittest.TestCase):
    def test_loader_rejects_non_benchmark_collection(self):
        from src.evaluation.benchmark_validation import load_benchmark_documents

        with self.assertRaisesRegex(ValueError, "only read advanced_rag_benchmark"):
            load_benchmark_documents("advanced_rag_documents")

    def test_validates_complete_source_inventory(self):
        inventory = validate_source_inventory(
            documents("alpha.pdf", "beta.pdf", "alpha.pdf"),
            EXPECTED
        )

        self.assertEqual(inventory["document_count"], 3)
        self.assertEqual(inventory["filenames"], ["alpha.pdf", "beta.pdf"])
        self.assertEqual(inventory["missing_sources"], [])
        self.assertEqual(inventory["unexpected_sources"], [])

    def test_reports_missing_expected_sources(self):
        with self.assertRaisesRegex(ValueError, "beta.pdf"):
            validate_source_inventory(documents("alpha.pdf"), EXPECTED)

    def test_reports_unexpected_sources(self):
        with self.assertRaisesRegex(ValueError, "extra.pdf"):
            validate_source_inventory(
                documents("alpha.pdf", "beta.pdf", "extra.pdf"),
                EXPECTED
            )

    def test_rejects_empty_collection(self):
        with self.assertRaisesRegex(ValueError, "no documents"):
            validate_source_inventory([], EXPECTED)



def test_loader_reads_only_existing_benchmark_collection(monkeypatch, tmp_path):
    from configs.benchmark_sources import BENCHMARK_SOURCES
    from configs import qdrant_config
    from src.evaluation.benchmark_validation import load_benchmark_documents

    class ReadOnlyClient:
        def __init__(self, path):
            self.path = path
            self.closed = False
            self.scroll_collection = None

        def collection_exists(self, collection_name):
            assert collection_name == "advanced_rag_benchmark"
            return True

        def scroll(self, **kwargs):
            self.scroll_collection = kwargs["collection_name"]
            points = [
                SimpleNamespace(
                    id=index,
                    payload={
                        "content": "benchmark content",
                        "metadata": {"filename": filename}
                    }
                )
                for index, filename in enumerate(BENCHMARK_SOURCES)
            ]
            return points, None

        def close(self):
            self.closed = True

    client = ReadOnlyClient(str(tmp_path))
    monkeypatch.setattr(qdrant_client, "QdrantClient", lambda path: client)
    monkeypatch.setitem(
        qdrant_config.QDRANT_CONFIG, "storage_path", str(tmp_path)
    )

    documents = load_benchmark_documents("advanced_rag_benchmark")

    assert len(documents) == len(BENCHMARK_SOURCES)
    assert client.scroll_collection == "advanced_rag_benchmark"
    assert client.closed is True


class LifecycleClient:
    def __init__(self, *, exists=True, scroll_error=None, payload=None, close_error=None):
        self.exists = exists
        self.scroll_error = scroll_error
        self.payload = payload
        self.close_error = close_error
        self.closed = False

    def collection_exists(self, collection_name):
        assert collection_name == "advanced_rag_benchmark"
        return self.exists

    def scroll(self, **kwargs):
        assert kwargs["collection_name"] == "advanced_rag_benchmark"
        if self.scroll_error is not None:
            raise self.scroll_error
        return [SimpleNamespace(id="point-1", payload=self.payload)], None

    def close(self):
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


def _patch_loader_client(monkeypatch, tmp_path, client_factory):
    from configs import qdrant_config
    from src.evaluation import benchmark_validation

    monkeypatch.setattr(qdrant_client, "QdrantClient", client_factory)
    monkeypatch.setitem(qdrant_config.QDRANT_CONFIG, "storage_path", str(tmp_path))
    monkeypatch.setattr(benchmark_validation, "_PENDING_BENCHMARK_CLIENTS", [])


def test_loader_reports_client_construction_failure(monkeypatch, tmp_path):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    construction_error = RuntimeError("client construction failed")
    _patch_loader_client(
        monkeypatch, tmp_path,
        lambda **kwargs: (_ for _ in ()).throw(construction_error),
    )

    with pytest.raises(RuntimeError) as raised:
        load_benchmark_documents("advanced_rag_benchmark")

    assert raised.value is construction_error


def test_loader_closes_client_after_collection_validation_failure(monkeypatch, tmp_path):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    client = LifecycleClient(exists=False)
    _patch_loader_client(monkeypatch, tmp_path, lambda **kwargs: client)

    with pytest.raises(ValueError, match="does not exist"):
        load_benchmark_documents("advanced_rag_benchmark")

    assert client.closed is True


def test_loader_closes_client_after_scroll_failure(monkeypatch, tmp_path):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    scroll_error = RuntimeError("scroll failed")
    client = LifecycleClient(scroll_error=scroll_error)
    _patch_loader_client(monkeypatch, tmp_path, lambda **kwargs: client)

    with pytest.raises(RuntimeError) as raised:
        load_benchmark_documents("advanced_rag_benchmark")

    assert raised.value is scroll_error
    assert client.closed is True


def test_loader_closes_client_after_payload_processing_failure(monkeypatch, tmp_path):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    client = LifecycleClient(payload=["malformed", "payload"])
    _patch_loader_client(monkeypatch, tmp_path, lambda **kwargs: client)

    with pytest.raises(AttributeError, match="get"):
        load_benchmark_documents("advanced_rag_benchmark")

    assert client.closed is True


def test_loader_preserves_operation_and_client_close_failures(monkeypatch, tmp_path):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    scroll_error = RuntimeError("scroll failed")
    close_error = RuntimeError("client close failed")
    client = LifecycleClient(scroll_error=scroll_error, close_error=close_error)
    _patch_loader_client(monkeypatch, tmp_path, lambda **kwargs: client)

    with pytest.raises(RuntimeError) as raised:
        load_benchmark_documents("advanced_rag_benchmark")

    assert raised.value is scroll_error
    assert raised.value.__cause__ is close_error
    assert client.closed is True
    from src.evaluation import benchmark_validation
    assert benchmark_validation._PENDING_BENCHMARK_CLIENTS == [client]


def test_loader_does_not_ignore_close_failure_after_successful_scroll(
    monkeypatch, tmp_path
):
    from src.evaluation.benchmark_validation import load_benchmark_documents

    close_error = RuntimeError("client close failed")
    client = LifecycleClient(close_error=close_error)
    _patch_loader_client(monkeypatch, tmp_path, lambda **kwargs: client)

    with pytest.raises(RuntimeError) as raised:
        load_benchmark_documents("advanced_rag_benchmark")

    assert raised.value is close_error
    assert client.closed is True
    from src.evaluation import benchmark_validation
    assert benchmark_validation._PENDING_BENCHMARK_CLIENTS == [client]


def test_loader_retries_failed_client_cleanup_before_opening_another(
    monkeypatch, tmp_path
):
    from src.evaluation import benchmark_validation
    from src.evaluation.benchmark_validation import load_benchmark_documents

    calls = []

    class RetryClient(LifecycleClient):
        def __init__(self, exists, fail_first_close=False):
            super().__init__(exists=exists)
            self.close_attempts = 0
            self.fail_first_close = fail_first_close

        def close(self):
            self.close_attempts += 1
            calls.append(("close", self, self.close_attempts))
            self.closed = True
            if self.fail_first_close and self.close_attempts == 1:
                raise RuntimeError("client close failed once")

    clients = [RetryClient(exists=True, fail_first_close=True), RetryClient(exists=False)]
    created = []

    def create_client(**kwargs):
        calls.append(("create", len(created)))
        client = clients[len(created)]
        created.append(client)
        return client

    _patch_loader_client(monkeypatch, tmp_path, create_client)

    with pytest.raises(RuntimeError, match="close failed once"):
        load_benchmark_documents("advanced_rag_benchmark")
    assert benchmark_validation._PENDING_BENCHMARK_CLIENTS == [clients[0]]

    with pytest.raises(ValueError, match="does not exist"):
        load_benchmark_documents("advanced_rag_benchmark")

    assert len(created) == 2
    assert calls[:3] == [
        ("create", 0),
        ("close", clients[0], 1),
        ("close", clients[0], 2),
    ]
    assert benchmark_validation._PENDING_BENCHMARK_CLIENTS == []
    assert clients[1].closed is True


if __name__ == "__main__":
    unittest.main()
