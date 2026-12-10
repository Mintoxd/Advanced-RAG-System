from langchain_google_genai import GoogleGenerativeAIEmbeddings
from configs.embedding_config import EMBEDDING_CONFIG


class EmbeddingEngine:

    def __init__(self):

        self.model = EMBEDDING_CONFIG["model"]
        self.dimensions = EMBEDDING_CONFIG["dimensions"]
        self.batch_size = EMBEDDING_CONFIG["batch_size"]

        if not self.model:
            raise ValueError("Embedding model is not configured.")

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.model
        )

    def embed_text(self, text):

        if not text or not text.strip():
            raise ValueError("Input text cannot be empty.")

        vector = self.embeddings.embed_query(text)

        if len(vector) != self.dimensions:
            raise ValueError("Unexpected embedding dimensions.")

        return vector

    def embed_documents(self, texts):

        if not texts:
            return []

        if any(not text or not text.strip() for text in texts):
            raise ValueError("Document texts cannot contain empty values.")

        all_vectors = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            batch_vectors = self.embeddings.embed_documents(batch)

            if len(batch_vectors) != len(batch):
                raise ValueError("Embedding count does not match input count.")

            if any(
                len(vector) != self.dimensions
                for vector in batch_vectors
            ):
                raise ValueError("Unexpected embedding dimensions.")

            all_vectors.extend(batch_vectors)

        return all_vectors