import os
import re
from collections.abc import Mapping
from types import SimpleNamespace

from qdrant_client import QdrantClient, models

from configs.qdrant_config import QDRANT_CONFIG
from configs.embedding_config import EMBEDDING_CONFIG


class VectorStore:

    _SHA256_PATTERN = re.compile(r"[a-fA-F0-9]{64}\Z")

    def __init__(self, collection_name=None, recreate=False):

        self.collection_name = (
            QDRANT_CONFIG.get("collection_name")
            if collection_name is None else collection_name
        )
        if not isinstance(self.collection_name, str) or not self.collection_name.strip():
            raise ValueError("Qdrant collection name is missing or invalid.")
        self.vector_size = QDRANT_CONFIG.get("vector_size")
        if isinstance(self.vector_size, bool) or not isinstance(self.vector_size, int) or self.vector_size <= 0:
            raise ValueError("Qdrant vector size must be a positive integer.")
        self.batch_size = EMBEDDING_CONFIG.get("batch_size")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("Qdrant batch size must be a positive integer.")
        if not isinstance(recreate, bool):
            raise ValueError("Qdrant recreate option must be a boolean.")
        storage_path = QDRANT_CONFIG.get("storage_path")
        if not isinstance(storage_path, (str, bytes, os.PathLike)) or not str(storage_path).strip():
            raise ValueError("Qdrant storage path is missing or invalid.")
        distance_name = QDRANT_CONFIG.get("distance_metric")
        if not isinstance(distance_name, str) or distance_name.upper() not in models.Distance.__members__:
            raise ValueError("Qdrant distance metric configuration is invalid.")

        self.client = QdrantClient(
            path=str(storage_path)
        )

        try:
            expected_distance = models.Distance[distance_name.upper()]
            collection_exists = self.client.collection_exists(self.collection_name)
            if collection_exists:
                self._validate_existing_collection(expected_distance)
                if recreate:
                    self.client.delete_collection(self.collection_name)
                    collection_exists = False

            if not collection_exists:

                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=expected_distance
                    )
                )
        except BaseException as error:
            try:
                self.client.close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def _validate_existing_collection(self, expected_distance):
        collection = self.client.get_collection(self.collection_name)
        vectors = getattr(
            getattr(getattr(collection, "config", None), "params", None),
            "vectors",
            None,
        )

        if isinstance(vectors, Mapping):
            if "size" in vectors and "distance" in vectors:
                vectors = SimpleNamespace(
                    size=vectors["size"], distance=vectors["distance"]
                )
            else:
                raise ValueError(
                    f"Existing Qdrant collection '{self.collection_name}' uses "
                    "named vectors, which this VectorStore cannot address safely."
                )

        actual_size = getattr(vectors, "size", None)
        actual_distance = getattr(vectors, "distance", None)
        if actual_size != self.vector_size:
            raise ValueError(
                f"Existing Qdrant collection '{self.collection_name}' has vector "
                f"size {actual_size!r}; configured size is {self.vector_size}."
            )

        if hasattr(actual_distance, "value"):
            actual_distance = actual_distance.value
        actual_distance_name = (
            str(actual_distance).rsplit(".", 1)[-1].upper()
            if actual_distance is not None else None
        )
        expected_distance_name = str(expected_distance.value).upper()
        if actual_distance_name != expected_distance_name:
            raise ValueError(
                f"Existing Qdrant collection '{self.collection_name}' uses distance "
                f"{actual_distance!r}; configured distance is {expected_distance_name}."
            )

    def store_chunks(self, chunks, vectors):

        if len(chunks) != len(vectors):
            raise ValueError(
                "Number of chunks must match number of vectors."
            )

        if not chunks:
            return 0

        total_stored = 0

        for start in range(0, len(chunks), self.batch_size):

            batch_chunks = chunks[start:start + self.batch_size]
            batch_vectors = vectors[start:start + self.batch_size]

            points = []

            for chunk, vector in zip(batch_chunks, batch_vectors):

                metadata = chunk["metadata"]

                if len(vector) != self.vector_size:
                    raise ValueError("Unexpected vector dimensions.")

                points.append(
                    models.PointStruct(
                        id=metadata["chunk_id"],
                        vector=vector,
                        payload={
                            "content": chunk["content"],
                            "metadata": metadata
                        }
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )

            total_stored += len(points)

        return total_stored

    def search_similar(
        self,
        query_vector,
        limit=5,
        metadata_filter=None
    ):

        if len(query_vector) != self.vector_size:
            raise ValueError("Unexpected query vector dimensions.")

        query_filter = None

        if metadata_filter:

            conditions = []

            for key, value in metadata_filter.items():

                conditions.append(
                    models.FieldCondition(
                        key=f"metadata.{key}",
                        match=models.MatchValue(value=value)
                    )
                )

            query_filter = models.Filter(must=conditions)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True
        )

        return results.points

    def get_all_documents(self, page_size=256):

        documents = []
        offset = None

        while True:

            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=page_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in points:
                if isinstance(point, Mapping):
                    point_id = point.get("id")
                    payload = point.get("payload")
                else:
                    point_id = getattr(point, "id", None)
                    payload = getattr(point, "payload", None)

                if (
                    isinstance(point_id, bool)
                    or not isinstance(point_id, (str, int))
                    or (isinstance(point_id, str) and not point_id.strip())
                    or not isinstance(payload, Mapping)
                ):
                    continue

                content = payload.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue

                raw_metadata = payload.get("metadata")
                metadata = dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {}
                file_hash = metadata.get("file_hash")
                if isinstance(file_hash, str) and self._SHA256_PATTERN.fullmatch(file_hash):
                    metadata["file_hash"] = file_hash.lower()
                else:
                    metadata.pop("file_hash", None)

                document_id = metadata.get("document_id")
                if not isinstance(document_id, str) or not document_id.strip():
                    metadata.pop("document_id", None)
                else:
                    metadata["document_id"] = document_id.strip()

                # The point ID is the identity used by Qdrant search. Keep BM25
                # and dense results aligned even if stored chunk metadata is bad.
                metadata["chunk_id"] = point_id

                documents.append({
                    "id": point_id,
                    "content": content,
                    "metadata": metadata
                })

            if next_offset is None:
                break

            offset = next_offset

        return documents

    def delete_by_file_hash(self, file_hash):

        if not isinstance(file_hash, str) or not file_hash:
            raise ValueError("file_hash must be a nonempty string.")

        selector = models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.file_hash",
                        match=models.MatchValue(value=file_hash)
                    )
                ]
            )
        )

        return self.client.delete(
            collection_name=self.collection_name,
            points_selector=selector,
            wait=True
        )

    def close(self):

        self.client.close()
