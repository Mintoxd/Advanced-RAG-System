import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.rrf import ReciprocalRankFusion


dense_results = [
    {
        "id": "document-A",
        "content": "Artificial Intelligence in healthcare.",
        "metadata": {"filename": "healthcare.txt"},
        "score": 0.95
    },
    {
        "id": "document-C",
        "content": "Machine Learning applications.",
        "metadata": {"filename": "machine_learning.txt"},
        "score": 0.89
    },
    {
        "id": "document-B",
        "content": "Medical diagnosis using AI.",
        "metadata": {"filename": "medical_ai.txt"},
        "score": 0.85
    }
]

bm25_results = [
    {
        "id": "document-B",
        "content": "Medical diagnosis using AI.",
        "metadata": {"filename": "medical_ai.txt"},
        "score": 8.5
    },
    {
        "id": "document-A",
        "content": "Artificial Intelligence in healthcare.",
        "metadata": {"filename": "healthcare.txt"},
        "score": 6.2
    },
    {
        "id": "document-D",
        "content": "Healthcare technology and innovation.",
        "metadata": {"filename": "healthcare_tech.txt"},
        "score": 4.1
    }
]


fusion = ReciprocalRankFusion()

results = fusion.fuse(
    [dense_results, bm25_results],
    limit=5
)

print("\nRECIPROCAL RANK FUSION RESULTS")
print("-----------------------------")

for index, result in enumerate(results, start=1):

    print(f"\nRank: {index}")
    print("Document ID:", result["id"])
    print("Filename:", result["metadata"]["filename"])
    print("RRF Score:", result["rrf_score"])
    print("Retrieval Ranks:", result["retrieval_ranks"])


assert len(results) == 4

assert results[0]["id"] == "document-A"
assert results[1]["id"] == "document-B"

assert len({
    result["id"] for result in results
}) == len(results)

assert all(
    result["rrf_score"] > 0
    for result in results
)

print("\nRRF TEST PASSED!")