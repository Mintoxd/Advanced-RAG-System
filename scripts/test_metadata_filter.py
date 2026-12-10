import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.vector_store import VectorStore


sample_chunks = [
    {
        "content": "Artificial Intelligence is transforming healthcare.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-001",
            "filename": "healthcare.pdf",
            "file_type": "PDF",
            "page_number": 1
        }
    },
    {
        "content": "Renewable energy is becoming increasingly important.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-002",
            "filename": "energy.pdf",
            "file_type": "PDF",
            "page_number": 1
        }
    },
    {
        "content": "Machine Learning enables computers to learn from data.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-003",
            "filename": "machine_learning.txt",
            "file_type": "TXT",
            "page_number": None
        }
    }
]

vectors = [
    [0.1] * 3072,
    [0.2] * 3072,
    [0.3] * 3072
]

store = VectorStore()

try:

    stored_count = store.store_chunks(
        sample_chunks,
        vectors
    )

    query_vector = [0.1] * 3072

    results = store.search_similar(
        query_vector,
        limit=10,
        metadata_filter={
            "file_type": "PDF"
        }
    )

    print("\nMETADATA FILTER RESULTS")
    print("-----------------------")
    print("Documents stored:", stored_count)
    print("Filtered results:", len(results))

    for result in results:
        print("\nFilename:", result.payload["metadata"]["filename"])
        print("File type:", result.payload["metadata"]["file_type"])

    assert stored_count == 3
    assert len(results) == 2

    assert all(
        result.payload["metadata"]["file_type"] == "PDF"
        for result in results
    )

    print("\nMETADATA FILTER TEST PASSED!")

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