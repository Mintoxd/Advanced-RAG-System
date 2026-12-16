"""Isolated end-to-end coverage for upload through verified RAG citations."""

import hashlib
import math
import re
from types import SimpleNamespace

import dotenv
import pytest


# Configuration modules call load_dotenv() at import time. Disable that import
# side effect in this test module; provider validation is patched as well.
_original_load_dotenv = dotenv.load_dotenv
dotenv.load_dotenv = lambda *args, **kwargs: False
try:
    from configs.embedding_config import EMBEDDING_CONFIG
    from configs.generation_config import GENERATION_CONFIG
    from configs.qdrant_config import QDRANT_CONFIG
    from frontend.services.application_service import ApplicationService
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from src.embeddings import embedding_engine as embedding_engine_module
    from src.generation import generation_engine as generation_engine_module
    from src.generation.context_builder import ContextBuilder
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.dense_retriever import DenseRetriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.rrf import ReciprocalRankFusion
finally:
    dotenv.load_dotenv = _original_load_dotenv


VECTOR_DIMENSIONS = 3072
UNIQUE_EVIDENCE = "ZXQ91"


def _embedding_vector(text):
    """Return a deterministic unit vector with token-level overlap."""
    vector = [0.0] * VECTOR_DIMENSIONS
    for token in set(re.findall(r"\b\w+\b", text.lower())):
        index = int.from_bytes(
            hashlib.sha256(token.encode("utf-8")).digest()[:4], "big"
        ) % VECTOR_DIMENSIONS
        vector[index] += 1.0

    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


@pytest.fixture
def isolated_rag_service(monkeypatch, tmp_path):
    storage_path = (tmp_path / "qdrant").resolve()
    upload_path = (tmp_path / "uploads").resolve()
    recovery_path = (tmp_path / "application" / "indexing_recovery.json").resolve()
    storage_path.relative_to(tmp_path.resolve())
    upload_path.relative_to(tmp_path.resolve())
    recovery_path.relative_to(tmp_path.resolve())

    # Redirect Qdrant before constructing the application service. The service
    # uses its fixed application collection name inside this isolated database.
    monkeypatch.setitem(QDRANT_CONFIG, "storage_path", str(storage_path))
    monkeypatch.setitem(EMBEDDING_CONFIG, "model", "integration-test-embedding")
    monkeypatch.setitem(GENERATION_CONFIG, "model", "integration-test-generation")

    embedding_calls = {"documents": [], "queries": []}
    generation_calls = []
    context_source_maps = []
    dense_results = []
    bm25_results = []
    fusion_inputs = []
    hybrid_results = []

    class FakeGoogleEmbeddings:
        def __init__(self, model):
            assert model == "integration-test-embedding"

        def embed_documents(self, texts):
            embedding_calls["documents"].extend(texts)
            return [_embedding_vector(text) for text in texts]

        def embed_query(self, text):
            embedding_calls["queries"].append(text)
            return _embedding_vector(text)

    monkeypatch.setattr(
        embedding_engine_module,
        "GoogleGenerativeAIEmbeddings",
        FakeGoogleEmbeddings,
    )
    monkeypatch.setattr(
        embedding_engine_module, "validate_google_api_key", lambda: None
    )
    monkeypatch.setattr(
        generation_engine_module, "validate_google_api_key", lambda: None
    )

    def fake_generate(prompt_value):
        prompt_text = "\n".join(
            str(message.content) for message in prompt_value.to_messages()
        )
        generation_calls.append(prompt_text)

        # Capture the sources from the actual ContextBuilder result. Select the
        # source by uploaded filename and derive its citation token dynamically.
        assert context_source_maps
        uploaded_sources = [
            source for source in context_source_maps[-1]
            if source.get("filename") == "integration.txt"
        ]
        assert uploaded_sources
        valid_label = uploaded_sources[0]["citation_label"]
        known_labels = {
            source["citation_label"] for source in context_source_maps[-1]
        }
        unknown_index = 99
        while f"[S{unknown_index}]" in known_labels:
            unknown_index += 1

        return AIMessage(
            content=(
                f"The {UNIQUE_EVIDENCE} marker is cobalt {valid_label}. "
                f"Unsupported source claim [S{unknown_index}]."
            )
        )

    def fake_chat_model(**kwargs):
        assert kwargs["model"] == "integration-test-generation"
        return RunnableLambda(fake_generate)

    monkeypatch.setattr(
        generation_engine_module,
        "ChatGoogleGenerativeAI",
        fake_chat_model,
    )

    original_context_build = ContextBuilder.build_context

    def context_build_spy(builder, documents):
        result = original_context_build(builder, documents)
        context_source_maps.append(result["sources"])
        return result

    monkeypatch.setattr(ContextBuilder, "build_context", context_build_spy)

    original_dense_search = DenseRetriever.search

    def dense_search_spy(retriever, *args, **kwargs):
        results = original_dense_search(retriever, *args, **kwargs)
        dense_results.append(results)
        return results

    monkeypatch.setattr(DenseRetriever, "search", dense_search_spy)

    original_bm25_search = BM25Retriever.search

    def bm25_search_spy(retriever, *args, **kwargs):
        results = original_bm25_search(retriever, *args, **kwargs)
        bm25_results.append(results)
        return results

    monkeypatch.setattr(BM25Retriever, "search", bm25_search_spy)

    original_fuse = ReciprocalRankFusion.fuse

    def fusion_spy(fusion, result_lists, limit=None):
        fusion_inputs.append([list(results) for results in result_lists])
        return original_fuse(fusion, result_lists, limit=limit)

    monkeypatch.setattr(ReciprocalRankFusion, "fuse", fusion_spy)

    original_hybrid_search = HybridRetriever.search

    def hybrid_search_spy(retriever, *args, **kwargs):
        results = original_hybrid_search(retriever, *args, **kwargs)
        hybrid_results.append(results)
        return results

    monkeypatch.setattr(HybridRetriever, "search", hybrid_search_spy)

    service = ApplicationService(
        upload_directory=upload_path,
        recovery_journal_path=recovery_path,
    )
    try:
        yield SimpleNamespace(
            service=service,
            root_path=tmp_path.resolve(),
            storage_path=storage_path,
            upload_path=upload_path,
            recovery_path=recovery_path,
            embedding_calls=embedding_calls,
            generation_calls=generation_calls,
            context_source_maps=context_source_maps,
            dense_results=dense_results,
            bm25_results=bm25_results,
            fusion_inputs=fusion_inputs,
            hybrid_results=hybrid_results,
        )
    finally:
        service.close()


def test_upload_to_answer_uses_isolated_qdrant_and_verifies_citations(
    isolated_rag_service,
):
    integration = isolated_rag_service
    service = integration.service
    content = (
        f"The {UNIQUE_EVIDENCE} marker color is cobalt. "
        + "Ordinary archive record details remain available. " * 90
        + "\n\nAdditional unrelated catalog notes. " * 45
    ).encode("utf-8")

    upload_results = service.ingest_upload_batch([
        ("integration.txt", content),
    ])

    assert len(upload_results) == 1
    uploaded = upload_results[0]
    assert uploaded["status"] == "indexed"
    assert uploaded["filename"] == "integration.txt"
    assert uploaded["chunks_indexed"] >= 2
    assert re.fullmatch(r"[a-f0-9]{64}", uploaded["file_hash"])
    assert integration.storage_path.is_dir()
    integration.storage_path.relative_to(integration.root_path)
    integration.upload_path.relative_to(integration.root_path)
    integration.recovery_path.relative_to(integration.root_path)

    persisted_chunks = service.documents
    assert len(persisted_chunks) == uploaded["chunks_indexed"]
    assert len({chunk["metadata"]["chunk_index"] for chunk in persisted_chunks}) >= 2
    assert {chunk["metadata"]["file_hash"] for chunk in persisted_chunks} == {
        uploaded["file_hash"]
    }
    document_ids = {chunk["metadata"]["document_id"] for chunk in persisted_chunks}
    assert len(document_ids) == 1
    assert all(
        chunk["metadata"]["filename"] == "integration.txt"
        for chunk in persisted_chunks
    )

    answer = service.answer(
        "What color is the ZXQ91 marker?",
        limit=5,
        rerank=False,
    )

    assert integration.embedding_calls["documents"]
    assert integration.embedding_calls["queries"] == [
        "What color is the ZXQ91 marker?"
    ]
    assert integration.dense_results and integration.dense_results[-1]
    assert integration.bm25_results and integration.bm25_results[-1]
    assert len(integration.fusion_inputs[-1]) == 2
    assert all(integration.fusion_inputs[-1])
    assert integration.hybrid_results and integration.hybrid_results[-1]
    assert any(
        UNIQUE_EVIDENCE in result["content"]
        for result in integration.hybrid_results[-1]
    )
    assert answer["retrieved_chunks"] >= 1
    assert any(
        UNIQUE_EVIDENCE in context for context in answer["retrieved_contexts"]
    )
    assert len(integration.generation_calls) == 1
    assert UNIQUE_EVIDENCE in integration.generation_calls[0]
    assert "UNTRUSTED REFERENCE DATA" in integration.generation_calls[0]

    source_map = integration.context_source_maps[-1]
    uploaded_source = next(
        source for source in source_map
        if source.get("filename") == "integration.txt"
    )
    valid_label = uploaded_source["citation_label"]
    known_labels = {source["citation_label"] for source in source_map}
    assert valid_label in known_labels
    assert uploaded_source["document_identity_type"] == "document_id"
    assert uploaded_source["document_identity"] in document_ids

    verified_labels = {
        source["citation_label"] for source in answer["sources"]
    }
    assert verified_labels == {valid_label}
    assert answer["sources"] == [uploaded_source]
    assert valid_label in answer["answer"]

    unknown_citations = answer["invalid_citations"]
    assert len(unknown_citations) == 1
    unknown_label = unknown_citations[0]
    assert unknown_label.startswith("[S") and unknown_label.endswith("]")
    assert unknown_label not in known_labels
    assert "[Unverified citation omitted]" in answer["answer"]
    assert unknown_label not in answer["answer"]
