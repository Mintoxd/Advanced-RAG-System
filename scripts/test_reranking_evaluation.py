import sys
import uuid
import csv
import time

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.hybrid_retriever import HybridRetriever
from src.evaluation.retrieval_metrics import evaluate_retrieval


# --------------------------------------------------
# SAMPLE DOCUMENTS
# --------------------------------------------------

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


# --------------------------------------------------
# EVALUATION QUERIES AND RELEVANT DOCUMENTS
# --------------------------------------------------

queries = [
    {
        "query": "How does RAG reduce hallucinations using grounded context?",
        "relevant_ids": [
            sample_chunks[0]["metadata"]["chunk_id"],
            sample_chunks[1]["metadata"]["chunk_id"]
        ]
    },
    {
        "query": "How does BM25 rank documents using keywords?",
        "relevant_ids": [
            sample_chunks[3]["metadata"]["chunk_id"]
        ]
    },
    {
        "query": "How does dense retrieval use vector embeddings?",
        "relevant_ids": [
            sample_chunks[2]["metadata"]["chunk_id"]
        ]
    },
    {
        "query": "What is Reciprocal Rank Fusion used for?",
        "relevant_ids": [
            sample_chunks[4]["metadata"]["chunk_id"]
        ]
    }
]


# --------------------------------------------------
# SETUP
# --------------------------------------------------

evaluation_run_id = str(uuid.uuid4())

for chunk in sample_chunks:
    chunk["metadata"]["evaluation_run_id"] = evaluation_run_id

retriever = HybridRetriever(sample_chunks)

output_path = (
    Path(__file__).resolve().parent.parent
    / "reports"
    / "evaluation"
    / "reranking_evaluation.csv"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

evaluation_results = []


try:

    # --------------------------------------------------
    # GENERATE AND STORE EMBEDDINGS
    # --------------------------------------------------

    print("\nGENERATING DOCUMENT EMBEDDINGS")

    texts = [
        chunk["content"]
        for chunk in sample_chunks
    ]

    vectors = (
        retriever.dense_retriever.embedding_engine
        .embed_documents(texts)
    )

    print("Embeddings generated:", len(vectors))

    print("\nSTORING DOCUMENTS")

    stored = (
        retriever.dense_retriever.vector_store
        .store_chunks(sample_chunks, vectors)
    )

    print("Documents stored:", stored)

    # --------------------------------------------------
    # EVALUATE BOTH RETRIEVAL METHODS
    # --------------------------------------------------

    for test_case in queries:

        query = test_case["query"]
        relevant_ids = test_case["relevant_ids"]

        print("\n" + "=" * 65)
        print("QUERY:", query)
        print("=" * 65)

        for rerank_enabled in [False, True]:

            method = (
                "Hybrid + Reranking"
                if rerank_enabled
                else "Hybrid"
            )

            start_time = time.perf_counter()

            results = retriever.search(
                query,
                rerank=rerank_enabled,
                metadata_filter={
                    "evaluation_run_id": evaluation_run_id
                }
            )

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            retrieved_ids = [
                result["id"]
                for result in results
            ]

            metrics = evaluate_retrieval(
                retrieved_ids,
                relevant_ids,
                k=5
            )

            evaluation_results.append({
                "query": query,
                "method": method,
                "precision_at_5": metrics["precision@5"],
                "recall_at_5": metrics["recall@5"],
                "mrr": metrics["mrr"],
                "latency_ms": round(latency, 2)
            })

            print(f"\nMethod: {method}")
            print("Retrieved documents:", len(results))
            print("Precision@5:", metrics["precision@5"])
            print("Recall@5:", metrics["recall@5"])
            print("MRR:", metrics["mrr"])
            print("Latency:", round(latency, 2), "ms")

    # --------------------------------------------------
    # EXPORT RESULTS
    # --------------------------------------------------

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "query",
                "method",
                "precision_at_5",
                "recall_at_5",
                "mrr",
                "latency_ms"
            ]
        )

        writer.writeheader()
        writer.writerows(evaluation_results)

    print("\n" + "=" * 65)
    print("RERANKING EVALUATION COMPLETED")
    print("=" * 65)

    print("Total evaluation records:", len(evaluation_results))
    print("Results saved to:", output_path)

finally:

    try:
        retriever.dense_retriever.vector_store.client.delete(
            collection_name=(
                retriever.dense_retriever.vector_store.collection_name
            ),
            points_selector=[
                chunk["metadata"]["chunk_id"]
                for chunk in sample_chunks
            ],
            wait=True
        )

    finally:
        retriever.close()
