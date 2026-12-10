import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.vector_store import VectorStore


test_chunks = [
    {
        "content": "Artificial Intelligence is transforming healthcare.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "test-document-001",
            "filename": "healthcare.txt",
            "chunk_index": 0,
            "page_number": None,
            "chunking_strategy": "recursive"
        }
    },
    {
        "content": "Renewable energy reduces dependence on fossil fuels.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "test-document-002",
            "filename": "energy.txt",
            "chunk_index": 0,
            "page_number": None,
            "chunking_strategy": "recursive"
        }
    }
]

test_vectors = [
    [0.1] * 3072,
    [0.2] * 3072
]

store = VectorStore()

try:
    stored_count = store.store_chunks(
        test_chunks,
        test_vectors
    )

    print("Chunks submitted:", len(test_chunks))
    print("Points stored:", stored_count)

    retrieved = store.client.retrieve(
        collection_name=store.collection_name,
        ids=[
            chunk["metadata"]["chunk_id"]
            for chunk in test_chunks
        ],
        with_payload=True,
        with_vectors=True
    )

    print("Points retrieved:", len(retrieved))

    for point in retrieved:
        print("\nRetrieved point:")
        print("ID:", point.id)
        print("Content:", point.payload["content"])
        print("Filename:", point.payload["metadata"]["filename"])
        print("Vector dimensions:", len(point.vector))

    assert stored_count == 2
    assert len(retrieved) == 2
    assert all(len(point.vector) == 3072 for point in retrieved)

    print("\nVECTOR STORAGE TEST PASSED!")

finally:
    store.client.delete(
        collection_name=store.collection_name,
        points_selector=[
            chunk["metadata"]["chunk_id"]
            for chunk in test_chunks
        ],
        wait=True
    )

    store.close()