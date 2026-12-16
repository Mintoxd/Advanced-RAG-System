from src.retrieval.hybrid_retriever import HybridRetriever

from src.generation.context_builder import ContextBuilder
from src.generation.generation_engine import GenerationEngine
from src.generation.citation_manager import CitationManager


class RAGPipeline:

    def __init__(self, documents, collection_name=None):

        if not documents:
            raise ValueError("Documents cannot be empty.")

        self.retriever = HybridRetriever(
            documents,
            collection_name=collection_name
        )

        try:
            self.context_builder = ContextBuilder()
            self.generation_engine = GenerationEngine()
            self.citation_manager = CitationManager()
        except BaseException as error:
            try:
                self.retriever.close()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def ask(
        self,
        question,
        limit=None,
        metadata_filter=None,
        rerank=False
    ):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        # STEP 1: RETRIEVE DOCUMENTS

        retrieved_documents = self.retriever.search(
            query=question,
            limit=limit,
            metadata_filter=metadata_filter,
            rerank=rerank
        )

        if not retrieved_documents:

            return {
                "answer": (
                    "I could not find sufficient information "
                    "in the provided documents."
                ),
                "sources": [],
                "retrieved_sources": [],
                "retrieved_contexts": [],
                "retrieved_chunks_details": [],
                "invalid_citations": [],
                "retrieved_chunks": 0,
                "model": None,
                "usage": {}
            }

        # STEP 2: PREPARE RETRIEVED CHUNK DETAILS

        retrieved_chunks_details = []

        for document in retrieved_documents:

            chunk_details = {

                "id": document.get("id"),

                "content": document.get("content", ""),

                "metadata": document.get("metadata", {}),

                "score": document.get("score")

            }

            if "rerank_score" in document:
                chunk_details["rerank_score"] = document["rerank_score"]

            retrieved_chunks_details.append(chunk_details)

        # STEP 3: BUILD CONTEXT

        context_result = self.context_builder.build_context(
            retrieved_documents
        )

        context = context_result["context"]

        sources = context_result["sources"]

        if not context.strip():

            return {
                "answer": (
                    "I could not find sufficient information "
                    "in the provided documents."
                ),
                "sources": [],
                "retrieved_sources": sources,
                "retrieved_contexts": [],
                "retrieved_chunks_details": retrieved_chunks_details,
                "invalid_citations": [],
                "retrieved_chunks": 0,
                "model": None,
                "usage": {}
            }

        # STEP 4: GENERATE ANSWER

        generation_result = self.generation_engine.generate(
            question=question,
            context=context
        )

        generated_answer = generation_result["answer"]

        # STEP 5: VALIDATE CITATIONS

        citation_result = self.citation_manager.validate_citations(
            answer=generated_answer,
            sources=sources
        )

        # STEP 6: RETURN RESULTS

        return {

            "answer": citation_result["answer"],

            "sources": citation_result["verified_citations"],

            "retrieved_sources": sources,

            "retrieved_contexts": context_result["retrieved_contexts"],

            "retrieved_chunks_details": retrieved_chunks_details,

            "invalid_citations": citation_result["invalid_citations"],

            "retrieved_chunks": context_result["chunks_used"],

            "model": generation_result["model"],

            "usage": generation_result["usage"]

        }

    def close(self):

        self.retriever.close()
