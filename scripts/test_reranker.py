import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.reranking.reranker import CrossEncoderReranker


query = "How does RAG reduce hallucinations?"


sample_documents = [

    {
        "id": "doc_1",
        "content": "RAG reduces hallucinations by retrieving relevant external information and grounding language model responses.",
        "metadata": {"filename": "rag.pdf"},
        "score": 0.85
    },

    {
        "id": "doc_2",
        "content": "Python is a popular programming language used for automation and data analysis.",
        "metadata": {"filename": "python.pdf"},
        "score": 0.72
    },

    {
        "id": "doc_3",
        "content": "Grounded context improves factual accuracy by allowing language models to reference reliable information.",
        "metadata": {"filename": "grounding.pdf"},
        "score": 0.80
    },

    {
        "id": "doc_4",
        "content": "Cloud computing provides scalable infrastructure for hosting applications.",
        "metadata": {"filename": "cloud.pdf"},
        "score": 0.65
    }

]


reranker = CrossEncoderReranker()

print("\nORIGINAL DOCUMENT ORDER")

for document in sample_documents:
    print(document["id"], "-", document["metadata"]["filename"])

results = reranker.rerank(
    query,
    sample_documents,
    top_k=3
)

print("\nRERANKED RESULTS")
print("-" * 50)

for rank, result in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Document:", result["metadata"]["filename"])
    print("Relevance Score:", round(result["rerank_score"], 4))

assert len(results) == 3

assert all("rerank_score" in result for result in results)

scores = [result["rerank_score"] for result in results]

assert scores == sorted(scores, reverse=True)

print("\nCROSS-ENCODER RERANKER TEST PASSED!")