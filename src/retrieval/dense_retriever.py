from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore

from configs.retrieval_config import RETRIEVAL_CONFIG


class DenseRetriever:

    def __init__(self, collection_name=None):

        dense_config = RETRIEVAL_CONFIG.get("dense")
        if not isinstance(dense_config, dict):
            raise ValueError("Dense retrieval configuration is invalid.")
        top_k = dense_config.get("top_k")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("Dense retrieval top_k must be a positive integer.")

        self.embedding_engine = EmbeddingEngine()

        vector_store = VectorStore(
            collection_name=collection_name
        )
        try:
            self.vector_store = vector_store
            self.top_k = top_k
        except BaseException as error:
            try:
                vector_store.close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def search(self, query, limit=None, metadata_filter=None):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_vector = self.embedding_engine.embed_text(query)

        results = self.vector_store.search_similar(
            query_vector,
            limit=limit or self.top_k,
            metadata_filter=metadata_filter
        )

        formatted_results = []

        for result in results:

            formatted_results.append({
                "id": result.id,
                "content": result.payload["content"],
                "metadata": result.payload["metadata"],
                "score": result.score
            })

        return formatted_results

    def close(self):

        self.vector_store.close()
