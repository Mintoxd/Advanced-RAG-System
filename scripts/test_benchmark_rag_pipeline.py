from src.embeddings.vector_store import VectorStore
from src.generation.rag_pipeline import RAGPipeline


COLLECTION_NAME = "advanced_rag_benchmark"


def main():

    vector_store = None
    rag_pipeline = None

    try:

        print("\n" + "=" * 65)
        print("BENCHMARK RAG PIPELINE TEST")
        print("=" * 65)

        # STEP 1: LOAD BENCHMARK DOCUMENTS

        print("\n[1/4] Loading benchmark documents...")

        vector_store = VectorStore(
            collection_name=COLLECTION_NAME
        )

        documents = vector_store.get_all_documents()

        print(f"Loaded {len(documents)} chunks.")

        vector_store.close()
        vector_store = None

        # STEP 2: INITIALIZE RAG PIPELINE

        print("\n[2/4] Initializing benchmark RAG pipeline...")

        rag_pipeline = RAGPipeline(
            documents=documents,
            collection_name=COLLECTION_NAME
        )

        print("RAG pipeline initialized.")

        # STEP 3: ASK A TEST QUESTION

        question = "What is Retrieval-Augmented Generation (RAG)?"

        print("\n[3/4] Running test question...")
        print("Question:", question)

        result = rag_pipeline.ask(
            question=question,
            limit=5,
            rerank=True
        )

        # STEP 4: VALIDATE RESULTS

        print("\n[4/4] Validating results...")

        assert result["answer"], "Generated answer is empty."

        assert result["retrieved_chunks"] > 0, (
            "No chunks were retrieved."
        )

        assert result["retrieved_contexts"], (
            "Retrieved contexts are missing."
        )

        assert result["model"], "Generation model is missing."

        print("\nANSWER:")
        print(result["answer"])

        print("\nRETRIEVED SOURCES:")

        for source in result["retrieved_sources"]:

            print(
                f"- {source['filename']} "
                f"(Page: {source['page_number']})"
            )

        print("\nRETRIEVED CHUNKS:", result["retrieved_chunks"])

        print("MODEL:", result["model"])

        print("USAGE:", result["usage"])

        print("\nVALIDATION:")

        print("Answer generated: PASS")
        print("Retrieved contexts available: PASS")
        print("Benchmark collection used: PASS")
        print("Generation model available: PASS")

        print("\n" + "=" * 65)
        print("BENCHMARK RAG PIPELINE TEST PASSED")
        print("=" * 65)

    finally:

        if rag_pipeline is not None:
            rag_pipeline.close()

        if vector_store is not None:
            vector_store.close()


if __name__ == "__main__":
    main()