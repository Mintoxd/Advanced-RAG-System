"""Regression coverage for Qdrant local storage locking and client cleanup."""

from qdrant_client import QdrantClient


def test_local_storage_lock_is_released_when_client_closes(tmp_path):
    storage_path = (tmp_path / "isolated-qdrant").resolve()
    assert storage_path.is_relative_to(tmp_path.resolve())

    first_client = None
    second_client = None
    reopened_client = None
    try:
        first_client = QdrantClient(path=str(storage_path))

        try:
            second_client = QdrantClient(path=str(storage_path))
        except RuntimeError as error:
            assert "already accessed by another instance of Qdrant client" in str(error)
        else:
            raise AssertionError("A second client unexpectedly opened the locked storage")

        first_client.close()
        first_client = None

        reopened_client = QdrantClient(path=str(storage_path))
        assert reopened_client.get_collections().collections == []
    finally:
        for client in (reopened_client, second_client, first_client):
            if client is not None:
                client.close()
