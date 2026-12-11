import sys
import uuid

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.hybrid_retriever import HybridRetriever


sample_chunks = [

    {
        "content": "Retrieval Augmented Generation improves language models by providing relevant external knowledge.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rag.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Grounded context helps reduce hallucinations by allowing language models to reference reliable documents.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "grounding.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Dense retrieval uses vector embeddings to identify semantically similar documents.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "dense.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "BM25 is a keyword based ranking algorithm used in information retrieval systems.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "bm25.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Reciprocal Rank Fusion combines rankings from multiple retrieval systems.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rrf.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Python is a programming language commonly used for data science and automation.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "python.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Neural networks learn patterns from training data through interconnected computational layers.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "neural.pdf",
            "file_type": "PDF"
        }
    },

    {
        "content": "Cloud computing provides scalable infrastructure for hosting modern software applications.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "cloud.pdf",
            "file_type": "PDF"
        }
    }

]


retriever = HybridRetriever(sample_chunks)

query = "How does RAG reduce hallucinations using grounded context?"

try:

    print("\nGENERATING DOCUMENT EMBEDDINGS")

    texts = [
        chunk["content"]
        for chunk in sample_chunks
    ]

    vectors = retriever.dense_retriever.embedding_engine.embed_documents(
        texts
    )

    print("Embeddings generated:", len(vectors))

    print("\nSTORING DOCUMENTS")

    stored = retriever.dense_retriever.vector_store.store_chunks(
        sample_chunks,
        vectors
    )

    print("Documents stored:", stored)

    print("\nSEARCHING WITHOUT RERANKING")

    original_results = retriever.search(
        query,
        rerank=False
    )

    for rank, result in enumerate(original_results, start=1):

        print(
            f"{rank}. {result['metadata']['filename']} "
            f"| RRF Score: {result['rrf_score']:.6f}"
        )

    print("\nSEARCHING WITH RERANKING")

    reranked_results = retriever.search(
        query,
        rerank=True
    )

    for rank, result in enumerate(reranked_results, start=1):

        print(
            f"{rank}. {result['metadata']['filename']} "
            f"| Rerank Score: {result['rerank_score']:.4f}"
        )

    assert len(original_results) <= 5

    assert len(reranked_results) <= 5

    assert all(
        "rerank_score" in result
        for result in reranked_results
    )

    scores = [
        result["rerank_score"]
        for result in reranked_results
    ]

    assert scores == sorted(scores, reverse=True)

    print("\nRERANKING PIPELINE TEST PASSED!")

finally:

    retriever.dense_retriever.vector_store.client.delete(
        collection_name=retriever.dense_retriever.vector_store.collection_name,
        points_selector=[
            chunk["metadata"]["chunk_id"]
            for chunk in sample_chunks
        ],
        wait=True
    )

    retriever.close()