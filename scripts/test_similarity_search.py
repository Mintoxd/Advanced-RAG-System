import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embedding_engine import EmbeddingEngine
from src.embeddings.vector_store import VectorStore


sample_chunks = [
    {
        "content": "Artificial Intelligence is transforming healthcare through medical diagnosis.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "test-001",
            "filename": "healthcare.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Solar panels convert sunlight into electricity for renewable energy.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "test-002",
            "filename": "energy.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Machine Learning helps doctors predict diseases using patient data.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "test-003",
            "filename": "medical_ml.txt",
            "chunk_index": 0
        }
    }
]

engine = EmbeddingEngine()
store = VectorStore()

try:
    texts = [chunk["content"] for chunk in sample_chunks]

    vectors = engine.embed_documents(texts)

    stored_count = store.store_chunks(
        sample_chunks,
        vectors
    )

    query = "How is artificial intelligence used in medical diagnosis?"

    query_vector = engine.embed_text(query)

    results = store.search_similar(
        query_vector,
        limit=3
    )

    print("\nSIMILARITY SEARCH RESULTS")
    print("-------------------------")
    print("Query:", query)
    print("Stored chunks:", stored_count)
    print("Retrieved chunks:", len(results))

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Content:", result.payload["content"])
        print("Filename:", result.payload["metadata"]["filename"])
        print("Similarity Score:", result.score)

    assert stored_count == 3
    assert len(results) == 3
    assert all(result.payload["content"] for result in results)

    print("\nSIMILARITY SEARCH TEST PASSED!")

finally:
    store.client.delete(
        collection_name=store.collection_name,
        points_selector=[
            chunk["metadata"]["chunk_id"]
            for chunk in sample_chunks
        ],
        wait=True
    )

    store.close()