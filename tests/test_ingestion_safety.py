from types import SimpleNamespace

from src.embeddings.pipeline import EmbeddingPipeline


def test_embedding_pipeline_embeds_and_stores_in_bounded_batches():
    pipeline = EmbeddingPipeline.__new__(EmbeddingPipeline)
    embed_calls = []
    store_calls = []
    pipeline.embedding_engine = SimpleNamespace(
        batch_size=2,
        embed_documents=lambda texts: embed_calls.append(list(texts))
        or [[float(len(texts)), float(index)] for index, _ in enumerate(texts)],
    )
    pipeline.vector_store = SimpleNamespace(
        store_chunks=lambda chunks, vectors: store_calls.append((len(chunks), len(vectors)))
        or len(chunks)
    )
    chunks = [
        {"content": f"chunk {index}", "metadata": {"chunk_id": str(index)}}
        for index in range(5)
    ]

    assert pipeline.index_chunks(chunks) == 5
    assert [len(batch) for batch in embed_calls] == [2, 2, 1]
    assert store_calls == [(2, 2), (2, 2), (1, 1)]
