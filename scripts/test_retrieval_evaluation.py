import sys
import uuid
import csv

from pathlib import Path
from collections import defaultdict
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.retrieval.hybrid_retriever import HybridRetriever

from src.evaluation.retrieval_metrics import (
    evaluate_retrieval
)


sample_chunks = [
    {
        "content": "Retrieval Augmented Generation improves language models by providing relevant external knowledge.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rag.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Grounded context helps reduce hallucinations by allowing language models to reference reliable documents.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "grounding.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Dense retrieval uses vector embeddings to identify semantically similar documents.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "dense.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "BM25 is a keyword based ranking algorithm used in information retrieval systems.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "bm25.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Reciprocal Rank Fusion combines rankings from multiple retrieval systems.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rrf.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Python is a programming language commonly used for data science and automation.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "python.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Neural networks learn patterns from training data through interconnected computational layers.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "neural.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    },
    {
        "content": "Cloud computing provides scalable infrastructure for hosting modern software applications.",
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "cloud.pdf",
            "file_type": "PDF",
            "evaluation_dataset": "phase5_eval"
        }
    }
]


evaluation_queries = [
    {
        "query": "How does RAG reduce hallucinations using grounded context?",
        "relevant_files": ["rag.pdf", "grounding.pdf"]
    },
    {
        "query": "Which keyword based ranking algorithm is used in information retrieval?",
        "relevant_files": ["bm25.pdf"]
    },
    {
        "query": "How do vector embeddings identify semantically similar documents?",
        "relevant_files": ["dense.pdf"]
    },
    {
        "query": "How are rankings from multiple retrieval systems combined?",
        "relevant_files": ["rrf.pdf"]
    }
]


retriever = HybridRetriever(sample_chunks)

evaluation_filter = {
    "evaluation_dataset": "phase5_eval"
}

k = 5

evaluation_rows = []

metrics_by_method = defaultdict(list)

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

    print("\nSTORING EVALUATION DOCUMENTS")

    stored = retriever.dense_retriever.vector_store.store_chunks(
        sample_chunks,
        vectors
    )

    print("Documents stored:", stored)

    for query_data in evaluation_queries:

        query = query_data["query"]

        relevant_files = query_data["relevant_files"]

        relevant_ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in sample_chunks
            if chunk["metadata"]["filename"] in relevant_files
        ]

        dense_results = retriever.dense_retriever.search(
            query,
            limit=k,
            metadata_filter=evaluation_filter
        )

        bm25_results = retriever.bm25_retriever.search(
            query,
            limit=k
        )

        hybrid_results = retriever.search(
            query,
            limit=k,
            metadata_filter=evaluation_filter
        )

        result_sets = {
            "Dense": dense_results,
            "BM25": bm25_results,
            "Hybrid": hybrid_results
        }

        for method, results in result_sets.items():

            retrieved_ids = [
                result["id"]
                for result in results
            ]

            metrics = evaluate_retrieval(
                retrieved_ids,
                relevant_ids,
                k=k
            )

            retrieved_files = [
                result["metadata"]["filename"]
                for result in results
            ]

            row = {
                "Query": query,
                "Method": method,
                "Precision@5": metrics["precision@5"],
                "Recall@5": metrics["recall@5"],
                "MRR": metrics["mrr"],
                "Retrieved Documents": ", ".join(retrieved_files)
            }

            evaluation_rows.append(row)

            for metric in ["precision@5", "recall@5", "mrr"]:
                metrics_by_method[method].append(
                    (metric, metrics[metric])
                )

            print("\nQuery:", query)
            print("Method:", method)
            print("Retrieved:", retrieved_files)
            print("Metrics:", metrics)

    print("\nAVERAGE RETRIEVAL PERFORMANCE")
    print("=" * 55)

    average_results = {}

    for method in ["Dense", "BM25", "Hybrid"]:

        method_rows = [
            row for row in evaluation_rows
            if row["Method"] == method
        ]

        averages = {
            "Precision@5": mean(
                row["Precision@5"] for row in method_rows
            ),
            "Recall@5": mean(
                row["Recall@5"] for row in method_rows
            ),
            "MRR": mean(
                row["MRR"] for row in method_rows
            )
        }

        average_results[method] = averages

        print("\n", method)
        print("Precision@5:", round(averages["Precision@5"], 4))
        print("Recall@5:", round(averages["Recall@5"], 4))
        print("MRR:", round(averages["MRR"], 4))

    output_path = (
        Path(__file__).resolve().parent.parent
        / "reports"
        / "evaluation"
        / "retrieval_evaluation.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Query",
                "Method",
                "Precision@5",
                "Recall@5",
                "MRR",
                "Retrieved Documents"
            ]
        )

        writer.writeheader()
        writer.writerows(evaluation_rows)

    print("\nEvaluation report saved to:")
    print(output_path)

    assert len(evaluation_rows) == 12

    print("\nRETRIEVAL EVALUATION TEST PASSED!")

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