from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore


class EmbeddingPipeline:

    def __init__(self):

        self.embedding_engine = EmbeddingEngine()
        self.vector_store = VectorStore()

    def index_chunks(self, chunks):

        if not chunks:
            return 0

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        vectors = self.embedding_engine.embed_documents(texts)

        stored_count = self.vector_store.store_chunks(
            chunks,
            vectors
        )

        return stored_count

    def search(self, query, limit=5):

        query_vector = self.embedding_engine.embed_text(query)

        results = self.vector_store.search_similar(
            query_vector,
            limit
        )

        return results

    def close(self):

        self.vector_store.close()