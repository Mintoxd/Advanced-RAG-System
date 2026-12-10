import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    evaluate_retrieval
)


retrieved_ids = ["A", "B", "C", "D", "E"]
relevant_ids = ["B", "D", "F"]

precision = precision_at_k(retrieved_ids, relevant_ids, 5)
recall = recall_at_k(retrieved_ids, relevant_ids, 5)
mrr = reciprocal_rank(retrieved_ids, relevant_ids)

print("\nRETRIEVAL METRICS TEST")
print("-" * 40)

print("Precision@5:", precision)
print("Recall@5:", round(recall, 4))
print("MRR:", mrr)

assert precision == 0.4
assert abs(recall - 0.6667) < 0.001
assert mrr == 0.5

results = evaluate_retrieval(
    retrieved_ids,
    relevant_ids,
    k=5
)

print("\nCombined Evaluation:", results)

print("\nRETRIEVAL METRICS TEST PASSED!")