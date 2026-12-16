import time

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from configs.embedding_config import EMBEDDING_CONFIG
from configs.runtime_validation import validate_embedding_config, validate_google_api_key


class EmbeddingEngine:

    def __init__(self):

        self.model = EMBEDDING_CONFIG["model"]
        self.dimensions = EMBEDDING_CONFIG["dimensions"]
        self.batch_size = EMBEDDING_CONFIG["batch_size"]

        self.max_retries = 3
        self.retry_delay = 65

        validate_google_api_key()
        validate_embedding_config(EMBEDDING_CONFIG)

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
            raise ValueError(
                "Document texts cannot contain empty values."
            )

        all_vectors = []

        total_batches = (
            len(texts) + self.batch_size - 1
        ) // self.batch_size

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start:start + self.batch_size]

            batch_number = (
                start // self.batch_size
            ) + 1

            print(
                f"Embedding batch {batch_number}/{total_batches} "
                f"({len(batch)} texts)..."
            )

            for attempt in range(self.max_retries + 1):

                try:

                    batch_vectors = (
                        self.embeddings.embed_documents(batch)
                    )

                    if len(batch_vectors) != len(batch):
                        raise ValueError(
                            "Embedding count does not match input count."
                        )

                    if any(
                        len(vector) != self.dimensions
                        for vector in batch_vectors
                    ):
                        raise ValueError(
                            "Unexpected embedding dimensions."
                        )

                    all_vectors.extend(batch_vectors)

                    print(
                        f"Batch {batch_number} completed successfully."
                    )

                    break

                except Exception as error:

                    error_message = str(error).upper()

                    is_rate_limit = (
                        "429" in error_message
                        or "RESOURCE_EXHAUSTED" in error_message
                    )

                    if not is_rate_limit:
                        raise

                    if attempt >= self.max_retries:
                        raise RuntimeError(
                            "Gemini embedding rate limit persisted "
                            "after maximum retries."
                        ) from error

                    wait_time = self.retry_delay * (attempt + 1)

                    print(
                        f"\nGemini rate limit reached."
                        f"\nRetry attempt: {attempt + 1}/{self.max_retries}"
                        f"\nWaiting {wait_time} seconds...\n"
                    )

                    time.sleep(wait_time)

        return all_vectors
