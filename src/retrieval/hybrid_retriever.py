from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.rrf import ReciprocalRankFusion
from src.reranking.reranker import CrossEncoderReranker

from configs.retrieval_config import RETRIEVAL_CONFIG
from configs.reranking_config import RERANKING_CONFIG


class HybridRetriever:

    def __init__(self, documents, collection_name=None):

        if not documents:
            raise ValueError("Documents cannot be empty.")

        self.dense_retriever = DenseRetriever(
            collection_name=collection_name
        )

        self.bm25_retriever = BM25Retriever(documents)

        self.rrf = ReciprocalRankFusion()

        self.final_top_k = RETRIEVAL_CONFIG["hybrid"]["final_top_k"]

        self.candidate_top_k = RERANKING_CONFIG["candidate_top_k"]

        self.reranker = None

    def search(self, query, limit=None, metadata_filter=None, rerank=False):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        final_limit = limit or self.final_top_k

        candidate_limit = (
            self.candidate_top_k if rerank else final_limit
        )

        dense_results = self.dense_retriever.search(
            query,
            limit=candidate_limit,
            metadata_filter=metadata_filter
        )

        bm25_results = self.bm25_retriever.search(
            query,
            limit=candidate_limit,
            metadata_filter=metadata_filter
        )

        fused_results = self.rrf.fuse(
            [dense_results, bm25_results],
            limit=candidate_limit
        )

        if rerank:

            if not RERANKING_CONFIG["enabled"]:
                raise ValueError("Reranking is disabled in configuration.")

            if self.reranker is None:
                self.reranker = CrossEncoderReranker()

            fused_results = self.reranker.rerank(
                query,
                fused_results,
                top_k=final_limit
            )

        return fused_results

    def close(self):

        self.dense_retriever.close()
