def precision_at_k(retrieved_ids, relevant_ids, k):

    if k <= 0:
        raise ValueError("K must be greater than zero.")

    if not relevant_ids:
        return None

    # Remove duplicate source IDs while preserving ranking
    retrieved = list(dict.fromkeys(retrieved_ids))[:k]

    relevant = set(relevant_ids)

    if not retrieved:
        return 0.0

    relevant_retrieved = sum(
        1 for document_id in retrieved
        if document_id in relevant
    )

    # Divide by the number of sources actually retrieved,
    # up to the maximum value of K.
    return relevant_retrieved / len(retrieved)


def recall_at_k(retrieved_ids, relevant_ids, k):

    if k <= 0:
        raise ValueError("K must be greater than zero.")

    if not relevant_ids:
        return None

    retrieved = list(dict.fromkeys(retrieved_ids))[:k]

    relevant = set(relevant_ids)

    relevant_retrieved = sum(
        1 for document_id in retrieved
        if document_id in relevant
    )

    return relevant_retrieved / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids):

    if not relevant_ids:
        return None

    retrieved = list(dict.fromkeys(retrieved_ids))

    relevant = set(relevant_ids)

    for rank, document_id in enumerate(retrieved, start=1):

        if document_id in relevant:
            return 1 / rank

    return 0.0


def evaluate_retrieval(retrieved_ids, relevant_ids, k=5):

    return {
        f"precision@{k}": precision_at_k(
            retrieved_ids,
            relevant_ids,
            k
        ),

        f"recall@{k}": recall_at_k(
            retrieved_ids,
            relevant_ids,
            k
        ),

        "mrr": reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )
    }