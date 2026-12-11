import sys
import uuid

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.generation.rag_pipeline import RAGPipeline


# ----------------------------------------
# SAMPLE DOCUMENTS
# ----------------------------------------

evaluation_run_id = str(uuid.uuid4())

sample_chunks = [

    {
        "content": (
            "Retrieval Augmented Generation combines "
            "information retrieval with generative language models."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rag_overview.pdf",
            "file_type": "PDF",
            "page_number": 1,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "RAG reduces hallucinations by retrieving relevant "
            "external information and providing grounded context "
            "to language models."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rag_benefits.pdf",
            "file_type": "PDF",
            "page_number": 2,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "Vector databases store numerical embeddings "
            "and support semantic similarity search."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "vector_database.pdf",
            "file_type": "PDF",
            "page_number": 3,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "BM25 is a keyword-based information retrieval "
            "algorithm used to rank relevant documents."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "bm25.pdf",
            "file_type": "PDF",
            "page_number": 4,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "Reciprocal Rank Fusion combines rankings "
            "from multiple retrieval systems."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "rrf.pdf",
            "file_type": "PDF",
            "page_number": 5,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "Python is a programming language used "
            "for automation and data science."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "python.pdf",
            "file_type": "PDF",
            "page_number": 1,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "Neural networks learn patterns from training data "
            "through interconnected computational layers."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "neural_networks.pdf",
            "file_type": "PDF",
            "page_number": 2,
            "evaluation_run_id": evaluation_run_id
        }
    },

    {
        "content": (
            "Cloud computing provides scalable infrastructure "
            "for hosting software applications."
        ),
        "metadata": {
            "chunk_id": str(uuid.uuid4()),
            "filename": "cloud_computing.pdf",
            "file_type": "PDF",
            "page_number": 3,
            "evaluation_run_id": evaluation_run_id
        }
    }

]


# ----------------------------------------
# INITIALIZE PIPELINE
# ----------------------------------------

pipeline = RAGPipeline(sample_chunks)


try:

    # ----------------------------------------
    # GENERATE AND STORE EMBEDDINGS
    # ----------------------------------------

    print("\nGENERATING DOCUMENT EMBEDDINGS")

    texts = [
        chunk["content"]
        for chunk in sample_chunks
    ]

    vectors = (
        pipeline.retriever
        .dense_retriever
        .embedding_engine
        .embed_documents(texts)
    )

    print("Embeddings generated:", len(vectors))

    print("\nSTORING DOCUMENTS")

    stored = (
        pipeline.retriever
        .dense_retriever
        .vector_store
        .store_chunks(sample_chunks, vectors)
    )

    print("Documents stored:", stored)

    # ----------------------------------------
    # ASK QUESTION
    # ----------------------------------------

    question = (
        "What is RAG and how does it reduce hallucinations?"
    )

    print("\nQUESTION:")
    print(question)

    print("\nRUNNING COMPLETE RAG PIPELINE...")

    result = pipeline.ask(
        question=question,
        metadata_filter={
            "evaluation_run_id": evaluation_run_id
        }
    )

    # ----------------------------------------
    # VALIDATE RESPONSE
    # ----------------------------------------

    assert result["answer"]

    assert result["retrieved_chunks"] > 0

    assert result["model"]

    assert isinstance(result["sources"], list)

    assert isinstance(result["usage"], dict)

    # ----------------------------------------
    # DISPLAY RESULTS
    # ----------------------------------------

    print("\n" + "=" * 60)

    print("GENERATED ANSWER:")

    print(result["answer"])

    print("\nVERIFIED SOURCES:")

    for source in result["sources"]:
        print(source)

    print("\nRETRIEVED SOURCES:")

    for source in result["retrieved_sources"]:
        print(source)

    print("\nINVALID CITATIONS:")
    print(result["invalid_citations"])

    print("\nRETRIEVED CHUNKS:")
    print(result["retrieved_chunks"])

    print("\nMODEL:")
    print(result["model"])

    print("\nTOKEN USAGE:")
    print(result["usage"])

    print("=" * 60)

    print("\nCOMPLETE RAG PIPELINE TEST PASSED!")

finally:

    try:

        pipeline.retriever.dense_retriever.vector_store.client.delete(
            collection_name=(
                pipeline.retriever.dense_retriever
                .vector_store.collection_name
            ),
            points_selector=[
                chunk["metadata"]["chunk_id"]
                for chunk in sample_chunks
            ],
            wait=True
        )

    finally:

        pipeline.close()