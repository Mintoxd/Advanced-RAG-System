import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embedding_engine import EmbeddingEngine
from src.retrieval.dense_retriever import DenseRetriever


sample_chunks = [
    {
        "content": "Artificial Intelligence and Machine Learning are transforming healthcare through disease prediction and medical diagnosis.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "dense-test-001",
            "filename": "healthcare.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Solar panels and wind turbines generate renewable electricity and reduce dependence on fossil fuels.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "dense-test-002",
            "filename": "energy.txt",
            "chunk_index": 0
        }
    },
    {
        "content": "Python is a popular programming language used for software development and automation.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "document_id": "dense-test-003",
            "filename": "programming.txt",
            "chunk_index": 0
        }
    }
]

retriever = DenseRetriever()

try:

    engine = EmbeddingEngine()

    texts = [chunk["content"] for chunk in sample_chunks]
    vectors = engine.embed_documents(texts)

    stored_count = retriever.vector_store.store_chunks(
        sample_chunks,
        vectors
    )

    query = "How is artificial intelligence used in medical diagnosis?"

    results = retriever.search(query, limit=3)

    print("\nDENSE RETRIEVAL RESULTS")
    print("----------------------")
    print("Query:", query)
    print("Documents indexed:", stored_count)
    print("Results retrieved:", len(results))

    for index, result in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Content:", result["content"])
        print("Source:", result["metadata"]["filename"])
        print("Similarity:", result["score"])

    assert stored_count == 3
    assert len(results) == 3
    assert all(result["content"] for result in results)
    assert all(result["metadata"]["filename"] for result in results)

    print("\nDENSE RETRIEVAL TEST PASSED!")

finally:

    retriever.vector_store.client.delete(
        collection_name=retriever.vector_store.collection_name,
        points_selector=[
            chunk["metadata"]["chunk_id"]
            for chunk in sample_chunks
        ],
        wait=True
    )

    retriever.close()