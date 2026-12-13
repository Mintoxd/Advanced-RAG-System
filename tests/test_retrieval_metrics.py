from src.evaluation.retrieval_metrics import (
    evaluate_retrieval,
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


def test_retrieval_metrics():

    retrieved_ids = [
        "rag_survey.pdf",
        "ragas_evaluation.pdf",
        "rag_survey.pdf"
    ]

    relevant_ids = [
        "rag_survey.pdf"
    ]

    results = evaluate_retrieval(
        retrieved_ids,
        relevant_ids,
        k=5
    )

    print("\nRetrieval Metric Test Results")

    for metric, score in results.items():
        print(f"{metric}: {score}")

    assert results["precision@5"] == 0.5
    assert results["recall@5"] == 1.0
    assert results["mrr"] == 1.0

    print("\nRETRIEVAL METRICS TEST PASSED!")


def test_empty_relevance_labels_return_none():
    retrieved_ids = ["rag_survey.pdf"]

    assert precision_at_k(retrieved_ids, [], 5) is None
    assert recall_at_k(retrieved_ids, [], 5) is None
    assert reciprocal_rank(retrieved_ids, []) is None


def test_deduplication_happens_before_k_cutoff_and_ranking():
    retrieved_ids = [
        "irrelevant.pdf",
        "irrelevant.pdf",
        "relevant_a.pdf",
        "relevant_a.pdf",
        "relevant_b.pdf",
        "irrelevant_tail.pdf"
    ]
    relevant_ids = ["relevant_a.pdf", "relevant_b.pdf"]

    results = evaluate_retrieval(
        retrieved_ids,
        relevant_ids,
        k=3
    )

    # De-duplicate irrelevant.pdf before the K cutoff; otherwise its duplicate
    # occupies two top slots and pushes relevant_b out of the top three.
    assert results["precision@3"] == 2 / 3
    assert results["recall@3"] == 1.0
    assert results["mrr"] == 0.5


def test_empty_retrieved_results_return_zero_for_nonempty_relevance():
    results = evaluate_retrieval(
        retrieved_ids=[],
        relevant_ids=["rag_survey.pdf"],
        k=5
    )

    assert results["precision@5"] == 0.0
    assert results["recall@5"] == 0.0
    assert results["mrr"] == 0.0


if __name__ == "__main__":
    test_retrieval_metrics()
