import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.chunk_metadata import add_chunk_metadata


sample_text = """
Artificial Intelligence is transforming healthcare.

Machine Learning enables computers to learn from data.

Deep Learning uses neural networks to identify patterns.
""" * 10

document_metadata = {
    "document_id": "test-document-001",
    "filename": "sample.pdf",
    "file_type": "PDF",
    "page_number": 1
}

chunker = RecursiveChunker()
chunks = chunker.split_text(sample_text)

enriched_chunks = add_chunk_metadata(
    chunks,
    document_metadata,
    "recursive"
)

print("TOTAL CHUNKS:", len(enriched_chunks))

for chunk in enriched_chunks:

    print("\nCHUNK METADATA")

    for key, value in chunk["metadata"].items():
        print(f"{key}: {value}")

assert len(enriched_chunks) > 0

assert all(
    chunk["metadata"]["chunk_id"]
    for chunk in enriched_chunks
)

assert all(
    chunk["metadata"]["document_id"] == "test-document-001"
    for chunk in enriched_chunks
)

assert all(
    chunk["metadata"]["chunking_strategy"] == "recursive"
    for chunk in enriched_chunks
)

assert len({
    chunk["metadata"]["chunk_id"]
    for chunk in enriched_chunks
}) == len(enriched_chunks)

print("\nCHUNK METADATA TEST PASSED!")