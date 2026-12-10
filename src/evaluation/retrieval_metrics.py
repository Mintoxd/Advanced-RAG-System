def precision_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = retrieved_ids[:k]
    relevant = set(relevant_ids)

    relevant_retrieved = sum(
        1 for document_id in retrieved
        if document_id in relevant
    )

    return relevant_retrieved / k


def recall_at_k(retrieved_ids, relevant_ids, k):
    if k <= 0:
        raise ValueError("K must be greater than zero.")

    if not relevant_ids:
        return 0.0

    retrieved = retrieved_ids[:k]
    relevant = set(relevant_ids)

    relevant_retrieved = sum(
        1 for document_id in retrieved
        if document_id in relevant
    )

    return relevant_retrieved / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    relevant = set(relevant_ids)

    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in relevant:
            return 1 / rank

    return 0.0


def evaluate_retrieval(retrieved_ids, relevant_ids, k=5):
    return {
        f"precision@{k}": precision_at_k(retrieved_ids, relevant_ids, k),
        f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr": reciprocal_rank(retrieved_ids, relevant_ids)
    }