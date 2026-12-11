import sys

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.generation.context_builder import ContextBuilder


sample_documents = [

    {
        "id": "chunk_1",
        "content": "RAG combines retrieval systems with language models.",
        "metadata": {
            "filename": "rag_overview.pdf",
            "page_number": 1,
            "file_type": "PDF",
            "chunk_id": "chunk_1",
            "chunk_index": 0
        }
    },

    {
        "id": "chunk_2",
        "content": "Vector databases store embeddings for semantic search.",
        "metadata": {
            "filename": "vector_database.pdf",
            "page_number": 3,
            "file_type": "PDF",
            "chunk_id": "chunk_2",
            "chunk_index": 1
        }
    },

    {
        "id": "chunk_3",
        "content": "BM25 performs keyword-based document retrieval.",
        "metadata": {
            "filename": "bm25_guide.pdf",
            "page_number": 5,
            "file_type": "PDF",
            "chunk_id": "chunk_3",
            "chunk_index": 2
        }
    }
]


builder = ContextBuilder()

result = builder.build_context(sample_documents)


# Validate context

assert result["context"]

assert "RAG combines retrieval systems" in result["context"]

assert "rag_overview.pdf" in result["context"]

assert "Page: 1" in result["context"]


# Validate sources

assert len(result["sources"]) == 3

assert result["sources"][0]["filename"] == "rag_overview.pdf"

assert result["sources"][1]["page_number"] == 3


# Validate chunk count

assert result["chunks_used"] == 3


# Validate empty input

empty_result = builder.build_context([])

assert empty_result["context"] == ""

assert empty_result["sources"] == []

assert empty_result["chunks_used"] == 0


# Validate maximum chunk limit

limited_result = builder.build_context(
    sample_documents * 3
)

assert limited_result["chunks_used"] <= builder.max_chunks


# Validate context size

assert len(result["context"]) <= builder.max_characters


print("Context Builder Test Passed!")

print("\nContext:")
print(result["context"])

print("\nSources:")
for source in result["sources"]:
    print(source)

print("\nChunks used:", result["chunks_used"])

print("\nCONTEXT BUILDER TEST PASSED!")