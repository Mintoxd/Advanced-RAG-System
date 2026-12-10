import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.pipeline import EmbeddingPipeline


sample_chunks = [
    {
        "content": "Artificial Intelligence is transforming healthcare through medical diagnosis.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-001",
            "filename": "healthcare.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Solar panels convert sunlight into electricity.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-002",
            "filename": "energy.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Machine Learning helps doctors predict diseases using patient data.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "document-003",
            "filename": "medical_ml.txt",
            "chunk_index": 0
        }
    }
]

pipeline = EmbeddingPipeline()

try:

    stored_count = pipeline.index_chunks(sample_chunks)

    query = "How is AI used in medical diagnosis?"

    results = pipeline.search(query, limit=3)

    print("\nCOMPLETE EMBEDDING PIPELINE RESULTS")
    print("-----------------------------------")
    print("Chunks indexed:", stored_count)
    print("Search query:", query)
    print("Retrieved results:", len(results))

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Content:", result.payload["content"])
        print("Source:", result.payload["metadata"]["filename"])
        print("Score:", result.score)

    assert stored_count == 3
    assert len(results) == 3

    print("\nEMBEDDING PIPELINE TEST PASSED!")

finally:

    pipeline.vector_store.client.delete(
        collection_name=pipeline.vector_store.collection_name,
        points_selector=[
            chunk["metadata"]["chunk_id"]
            for chunk in sample_chunks
        ],
        wait=True
    )

    pipeline.close()