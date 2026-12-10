from configs.retrieval_config import RETRIEVAL_CONFIG


class ReciprocalRankFusion:

    def __init__(self):

        self.k = RETRIEVAL_CONFIG["hybrid"]["rrf_constant"]

    def fuse(self, result_lists, limit=None):

        fused_results = {}

        for results in result_lists:

            for rank, result in enumerate(results, start=1):

                document_id = result["id"]

                if document_id not in fused_results:

                    fused_results[document_id] = {
                        **result,
                        "rrf_score": 0.0,
                        "retrieval_ranks": []
                    }

                fused_results[document_id]["rrf_score"] += (
                    1 / (self.k + rank)
                )

                fused_results[document_id]["retrieval_ranks"].append(rank)

        ranked_results = sorted(
            fused_results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True
        )

        if limit is None:
            limit = RETRIEVAL_CONFIG["hybrid"]["final_top_k"]

        return ranked_results[:limit]