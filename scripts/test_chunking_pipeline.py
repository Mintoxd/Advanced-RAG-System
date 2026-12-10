import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.pipeline import ChunkingPipeline


sample_documents = [
    {
        "content": """
        Artificial Intelligence is transforming healthcare.

        Machine Learning enables computers to learn from data.

        Deep Learning uses neural networks to identify patterns.
        """ * 15,

        "metadata": {
            "document_id": "document-001",
            "filename": "healthcare.txt",
            "file_type": "TXT",
            "page_number": None
        }
    },

    {
        "content": """
        Renewable energy is becoming increasingly important.

        Solar panels convert sunlight into electricity.

        Wind turbines generate power using moving air.
        """ * 15,

        "metadata": {
            "document_id": "document-002",
            "filename": "renewable_energy.txt",
            "file_type": "TXT",
            "page_number": None
        }
    }
]


pipeline = ChunkingPipeline(strategy="recursive")

chunks = pipeline.process_documents(sample_documents)

print("\nCHUNKING PIPELINE RESULTS")
print("-------------------------")
print("Input documents:", len(sample_documents))
print("Generated chunks:", len(chunks))

for chunk in chunks:
    print(
        "\nFilename:", chunk["metadata"]["filename"],
        "| Chunk:", chunk["metadata"]["chunk_index"],
        "| Characters:", chunk["metadata"]["character_count"],
        "| Strategy:", chunk["metadata"]["chunking_strategy"]
    )

assert len(chunks) > 0

assert {
    chunk["metadata"]["document_id"]
    for chunk in chunks
} == {"document-001", "document-002"}

assert all(
    chunk["metadata"]["chunking_strategy"] == "recursive"
    for chunk in chunks
)

assert all(
    chunk["metadata"]["chunk_id"]
    for chunk in chunks
)

assert len({
    chunk["metadata"]["chunk_id"]
    for chunk in chunks
}) == len(chunks)

print("\nCHUNKING PIPELINE TEST PASSED!")