import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.bm25_retriever import BM25Retriever


sample_documents = [

    {
        "content": "Python is widely used for artificial intelligence and machine learning development.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "python.txt"
        }
    },

    {
        "content": "Solar panels convert sunlight into electricity and support renewable energy.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "energy.txt"
        }
    },

    {
        "content": "Machine learning algorithms analyze data and identify patterns.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "machine_learning.txt"
        }
    },

    {
        "content": "Python programming is popular for automation and software development.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "programming.txt"
        }
    },

    {
        "content": "Blockchain technology supports decentralized financial transactions.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "blockchain.txt"
        }
    },

    {
        "content": "Cloud computing provides scalable infrastructure for enterprise applications.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "cloud.txt"
        }
    }
]


retriever = BM25Retriever(sample_documents)

query = "Python machine learning"

results = retriever.search(query, limit=6)

print("\nBM25 RETRIEVAL RESULTS")
print("----------------------")
print("Query:", query)
print("Results retrieved:", len(results))

for index, result in enumerate(results, start=1):

    print(f"\nResult {index}")
    print("Content:", result["content"])
    print("Source:", result["metadata"]["filename"])
    print("BM25 Score:", result["score"])

assert len(results) > 0
assert results[0]["score"] > 0

print("\nBM25 RETRIEVAL TEST PASSED!")