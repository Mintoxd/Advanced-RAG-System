from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.rrf import ReciprocalRankFusion

from configs.retrieval_config import RETRIEVAL_CONFIG


class HybridRetriever:

    def __init__(self, documents):

        if not documents:
            raise ValueError("Documents cannot be empty.")

        self.dense_retriever = DenseRetriever()
        self.bm25_retriever = BM25Retriever(documents)
        self.rrf = ReciprocalRankFusion()

        self.final_top_k = RETRIEVAL_CONFIG["hybrid"]["final_top_k"]

    def search(self, query, limit=None, metadata_filter=None):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        dense_results = self.dense_retriever.search(
            query,
            metadata_filter=metadata_filter
        )

        bm25_results = self.bm25_retriever.search(query)

        fused_results = self.rrf.fuse(
            [dense_results, bm25_results],
            limit=limit or self.final_top_k
        )

        return fused_results

    def close(self):

        self.dense_retriever.close()