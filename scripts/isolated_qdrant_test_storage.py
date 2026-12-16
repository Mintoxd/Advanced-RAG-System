"""Disposable local Qdrant storage for manually run integration scripts."""

import shutil
import tempfile
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from configs.qdrant_config import QDRANT_CONFIG


PROTECTED_COLLECTION_NAMES = frozenset({
    "advanced_rag_documents",
    "advanced_rag_benchmark",
})


def _paths_overlap(first, second):
    first = Path(first).resolve()
    second = Path(second).resolve()
    try:
        first.relative_to(second)
        return True
    except ValueError:
        pass
    try:
        second.relative_to(first)
        return True
    except ValueError:
        return False


class IsolatedQdrantTestStorage:
    """Own one disposable Qdrant directory, collection, and set of point IDs."""

    def __init__(
        self,
        vector_size=3072,
        collection_name=None,
        client_factory=None,
        temp_directory_factory=None,
        protected_storage_path=None,
    ):
        self.vector_size = vector_size
        self.collection_name = collection_name or f"manual_test_{uuid.uuid4().hex}"
        self._client_factory = client_factory
        self._temp_directory_factory = temp_directory_factory
        self._protected_storage_path = Path(
            protected_storage_path or QDRANT_CONFIG["storage_path"]
        )
        self.storage_path = None
        self.client = None
        self._collection_created = False
        self._issued_point_ids = set()
        self._owned_point_ids = set()
        self._client_closed = False

    def _validate_configuration(self):
        if self.collection_name in PROTECTED_COLLECTION_NAMES:
            raise ValueError(
                f"Refusing to use protected Qdrant collection {self.collection_name}."
            )
        if not isinstance(self.vector_size, int) or self.vector_size <= 0:
            raise ValueError("Qdrant vector_size must be a positive integer.")

        temporary_parent = Path(tempfile.gettempdir()).resolve()
        protected_storage = self._protected_storage_path.resolve()
        try:
            temporary_parent.relative_to(protected_storage)
        except ValueError:
            pass
        else:
            raise RuntimeError(
                "System temporary storage is inside the configured project Qdrant storage."
            )

    def __enter__(self):
        self._validate_configuration()
        directory_factory = self._temp_directory_factory or tempfile.mkdtemp
        temporary_path = directory_factory(
            prefix="advanced_rag_qdrant_manual_test_",
            dir=str(Path(tempfile.gettempdir()).resolve()),
        )
        self.storage_path = Path(temporary_path).resolve()
        if _paths_overlap(self.storage_path, self._protected_storage_path):
            raise RuntimeError(
                "Disposable Qdrant storage overlaps the configured project storage."
            )

        try:
            client_factory = self._client_factory or QdrantClient
            self.client = client_factory(path=str(self.storage_path))
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            self._collection_created = True
            return self
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def new_point_id(self):
        point_id = str(uuid.uuid4())
        self._issued_point_ids.add(point_id)
        return point_id

    def upsert_owned(self, points):
        if self.client is None or not self._collection_created:
            raise RuntimeError("Isolated Qdrant collection is not ready.")

        point_ids = [point.id for point in points]
        if (
            not point_ids
            or len(point_ids) != len(set(point_ids))
            or any(point_id not in self._issued_point_ids for point_id in point_ids)
        ):
            raise ValueError("Only unique point IDs issued by this test may be upserted.")

        # Track attempted IDs before upsert so a partial write is still cleaned up.
        self._owned_point_ids.update(point_ids)
        return self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def close(self):
        cleanup_error = None
        if self.client is not None and self._collection_created and self._owned_point_ids:
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(
                        points=sorted(self._owned_point_ids)
                    ),
                    wait=True,
                )
            except BaseException as error:
                cleanup_error = error

        if self.client is not None and not self._client_closed:
            try:
                self.client.close()
                self._client_closed = True
            except BaseException as error:
                if cleanup_error is None:
                    cleanup_error = error
                else:
                    cleanup_error = BaseExceptionGroup(
                        "Qdrant point deletion and client close both failed.",
                        [cleanup_error, error],
                    )

        if self.client is None:
            self._client_closed = True

        # Never remove local Qdrant storage while its client may still hold it.
        if self.storage_path is not None and self._client_closed:
            resolved_path = self.storage_path.resolve()
            if resolved_path != self.storage_path:
                raise RuntimeError("Refusing to clean an unexpected Qdrant path.")
            if _paths_overlap(resolved_path, self._protected_storage_path):
                raise RuntimeError("Refusing to clean protected Qdrant storage.")
            shutil.rmtree(resolved_path)
            self.storage_path = None

        if cleanup_error is not None:
            raise cleanup_error

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False
