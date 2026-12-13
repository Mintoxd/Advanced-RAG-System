import re

from rank_bm25 import BM25Okapi
from configs.retrieval_config import RETRIEVAL_CONFIG


class BM25Retriever:

    def __init__(self, documents):

        if not documents:
            raise ValueError("Documents cannot be empty.")

        self.documents = documents
        self.top_k = RETRIEVAL_CONFIG["bm25"]["top_k"]

        self.tokenized_documents = [
            self.tokenize(document["content"])
            for document in documents
        ]

        self.bm25 = BM25Okapi(self.tokenized_documents)

    def tokenize(self, text):

        return re.findall(r"\b\w+\b", text.lower())

    def search(self, query, limit=None, metadata_filter=None):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        tokenized_query = self.tokenize(query)

        scores = self.bm25.get_scores(tokenized_query)

        candidate_indices = range(len(scores))

        if metadata_filter:
            candidate_indices = []

            for index, document in enumerate(self.documents):
                metadata = document.get("metadata") or {}

                if all(
                    key in metadata and metadata[key] == value
                    for key, value in metadata_filter.items()
                ):
                    candidate_indices.append(index)

        ranked_indices = sorted(
            candidate_indices,
            key=lambda index: scores[index],
            reverse=True
        )

        top_k = limit or self.top_k

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            document = self.documents[index]

            results.append({
                "id": document["metadata"]["chunk_id"],
                "content": document["content"],
                "metadata": document["metadata"],
                "score": float(scores[index])
            })

            if len(results) >= top_k:
                break

        return results
