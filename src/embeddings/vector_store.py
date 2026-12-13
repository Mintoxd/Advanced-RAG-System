from qdrant_client import QdrantClient, models

from configs.qdrant_config import QDRANT_CONFIG
from configs.embedding_config import EMBEDDING_CONFIG


class VectorStore:

    def __init__(self, collection_name=None, recreate=False):

        self.collection_name = (
            collection_name or QDRANT_CONFIG["collection_name"]
        )

        self.vector_size = QDRANT_CONFIG["vector_size"]
        self.batch_size = EMBEDDING_CONFIG["batch_size"]

        self.client = QdrantClient(
            path=QDRANT_CONFIG["storage_path"]
        )

        if recreate and self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        if not self.client.collection_exists(self.collection_name):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE
                )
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

                payload = point.payload or {}

                content = payload.get("content", "")
                metadata = payload.get("metadata", {})

                if not content:
                    continue

                documents.append({
                    "id": point.id,
                    "content": content,
                    "metadata": metadata
                })

            if next_offset is None:
                break

            offset = next_offset

        return documents

    def close(self):

        self.client.close()