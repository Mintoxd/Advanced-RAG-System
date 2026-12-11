import torch

from sentence_transformers import CrossEncoder

from configs.reranking_config import RERANKING_CONFIG


class CrossEncoderReranker:

    def __init__(self):

        self.model_name = RERANKING_CONFIG["model_name"]

        self.batch_size = RERANKING_CONFIG["batch_size"]

        self.max_length = RERANKING_CONFIG["max_length"]

        self.final_top_k = RERANKING_CONFIG["final_top_k"]

        self.device = RERANKING_CONFIG["device"]

        if self.device is None:
            self.device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        print(f"Loading Cross-Encoder: {self.model_name}")
        print(f"Using device: {self.device}")

        self.model = CrossEncoder(
            self.model_name,
            max_length=self.max_length,
            device=self.device
        )

        print("Cross-Encoder loaded successfully.")

    def rerank(self, query, documents, top_k=None):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not documents:
            return []

        top_k = top_k or self.final_top_k

        pairs = [
            [query, document["content"]]
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        reranked_results = []

        for document, score in zip(documents, scores):

            reranked_results.append({
                **document,
                "rerank_score": float(score)
            })

        reranked_results.sort(
            key=lambda result: result["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]