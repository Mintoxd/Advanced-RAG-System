from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore


class EmbeddingPipeline:

    def __init__(self, collection_name=None):

        self.embedding_engine = EmbeddingEngine()
        self.vector_store = VectorStore(collection_name=collection_name)

    def index_chunks(self, chunks):

        if not chunks:
            return 0

        batch_size = getattr(self.embedding_engine, "batch_size", len(chunks))
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Embedding batch size must be a positive integer.")

        total_stored = 0
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start:start + batch_size]
            texts = [chunk["content"] for chunk in batch_chunks]
            vectors = self.embedding_engine.embed_documents(texts)
            if len(vectors) != len(batch_chunks):
                raise ValueError("Embedding count does not match chunk count.")
            total_stored += self.vector_store.store_chunks(batch_chunks, vectors)

        return total_stored

    def search(self, query, limit=5):

        query_vector = self.embedding_engine.embed_text(query)

        results = self.vector_store.search_similar(
            query_vector,
            limit
        )

        return results

    def close(self):

        self.vector_store.close()
