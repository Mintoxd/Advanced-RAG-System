from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.rrf import ReciprocalRankFusion


def make_document(chunk_id, content, tenant):
    return {
        "content": content,
        "metadata": {
            "chunk_id": chunk_id,
            "tenant": tenant,
            "file_type": "PDF"
        }
    }


def make_documents():
    # The excluded document has the strongest BM25 score. The unrelated
    # documents make "needle" sufficiently selective for a positive score.
    documents = [
        make_document(
            "excluded-high-score",
            "needle needle needle needle needle needle needle",
            "other"
        ),
        make_document("allowed", "needle", "allowed")
    ]
    documents.extend(
        make_document(f"unrelated-{index}", f"unrelatedword{index} text", "other")
        for index in range(8)
    )
    return documents


class RecordingDenseRetriever:
    def __init__(self, results=None):
        self.results = results
        self.seen_filter = None

    def search(self, query, limit=None, metadata_filter=None):
        self.seen_filter = metadata_filter
        results = self.results
        if results is None:
            results = [
                {
                    "id": document["metadata"]["chunk_id"],
                    "content": document["content"],
                    "metadata": document["metadata"],
                    "score": 1.0
                }
                for document in make_documents()
            ]

        if metadata_filter:
            results = [
                result
                for result in results
                if all(
                    (result.get("metadata") or {}).get(key) == value
                    for key, value in metadata_filter.items()
                )
            ]

        return results[:limit]

    def close(self):
        pass


class RecordingBM25Retriever(BM25Retriever):
    def search(self, query, limit=None, metadata_filter=None):
        self.seen_filter = metadata_filter
        return super().search(
            query,
            limit=limit,
            metadata_filter=metadata_filter
        )


def make_hybrid_retriever(documents, dense_results=None):
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.dense_retriever = RecordingDenseRetriever(dense_results)
    retriever.bm25_retriever = RecordingBM25Retriever(documents)
    retriever.rrf = ReciprocalRankFusion()
    retriever.final_top_k = 5
    retriever.candidate_top_k = 10
    retriever.reranker = None
    return retriever


def test_dense_and_bm25_receive_and_apply_same_filter():
    documents = make_documents()
    retriever = make_hybrid_retriever(documents)
    metadata_filter = {"tenant": "allowed", "file_type": "PDF"}

    results = retriever.search(
        "needle",
        limit=1,
        metadata_filter=metadata_filter
    )

    assert retriever.dense_retriever.seen_filter == metadata_filter
    assert retriever.bm25_retriever.seen_filter == metadata_filter
    assert [result["id"] for result in results] == ["allowed"]
    assert all(
        result["metadata"]["tenant"] == "allowed"
        and result["metadata"]["file_type"] == "PDF"
        for result in results
    )


def test_excluded_dense_document_cannot_reenter_through_bm25():
    documents = make_documents()
    retriever = make_hybrid_retriever(documents, dense_results=[])

    # Without filtering, this excluded document is BM25's top result and
    # would occupy the only candidate slot.
    assert retriever.bm25_retriever.search("needle", limit=1)[0]["id"] == (
        "excluded-high-score"
    )

    results = retriever.search(
        "needle",
        limit=1,
        metadata_filter={"tenant": "allowed"}
    )

    assert [result["id"] for result in results] == ["allowed"]


def test_unfiltered_hybrid_retrieval_still_returns_results():
    documents = make_documents()
    retriever = make_hybrid_retriever(documents)

    results = retriever.search("needle", limit=2)

    assert results
    assert retriever.dense_retriever.seen_filter is None
    assert retriever.bm25_retriever.seen_filter is None
    assert "excluded-high-score" in {
        result["id"] for result in results
    }


def test_empty_filtered_results_return_empty_list():
    documents = make_documents()
    retriever = make_hybrid_retriever(documents, dense_results=[])

    results = retriever.search(
        "needle",
        limit=5,
        metadata_filter={"tenant": "missing"}
    )

    assert results == []


def test_bm25_filter_is_applied_before_candidate_limit():
    retriever = RecordingBM25Retriever(make_documents())

    results = retriever.search(
        "needle",
        limit=1,
        metadata_filter={"tenant": "allowed"}
    )

    assert [result["id"] for result in results] == ["allowed"]


def test_none_filter_value_excludes_missing_metadata_key():
    documents = [
        {
            "content": "needle needle needle",
            "metadata": {"chunk_id": "missing-key"}
        },
        {
            "content": "needle",
            "metadata": {"chunk_id": "explicit-none", "tag": None}
        }
    ]
    documents.extend(
        make_document(f"unrelated-{index}", f"unrelatedword{index} text", "other")
        for index in range(8)
    )
    retriever = BM25Retriever(documents)

    results = retriever.search(
        "needle",
        limit=5,
        metadata_filter={"tag": None}
    )

    assert [result["id"] for result in results] == ["explicit-none"]
