from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore

from configs.retrieval_config import RETRIEVAL_CONFIG


class DenseRetriever:

    def __init__(self, collection_name=None):

        self.embedding_engine = EmbeddingEngine()

        self.vector_store = VectorStore(
            collection_name=collection_name
        )

        self.top_k = RETRIEVAL_CONFIG["dense"]["top_k"]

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