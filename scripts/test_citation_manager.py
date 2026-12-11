import sys

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from src.generation.citation_manager import CitationManager


manager = CitationManager()


sources = [

    {
        "filename": "rag_overview.pdf",
        "page_number": 2,
        "file_type": "PDF",
        "chunk_id": "chunk_1"
    },

    {
        "filename": "vector_database.pdf",
        "page_number": 5,
        "file_type": "PDF",
        "chunk_id": "chunk_2"
    },

    {
        "filename": "notes.txt",
        "page_number": None,
        "file_type": "TXT",
        "chunk_id": "chunk_3"
    }

]


# Test 1: Valid citations

answer = """
RAG combines retrieval with language generation.
[Source: rag_overview.pdf, Page: 2]

Vector databases store embeddings.
[Source: vector_database.pdf, Page: 5]
"""

result = manager.validate_citations(answer, sources)

assert len(result["verified_citations"]) == 2

assert len(result["invalid_citations"]) == 0


# Test 2: Invalid citation

answer = """
RAG retrieves external information.
[Source: research_paper.pdf, Page: 10]
"""

result = manager.validate_citations(answer, sources)

assert len(result["verified_citations"]) == 0

assert len(result["invalid_citations"]) == 1

assert "[Unverified citation omitted]" in result["answer"]


# Test 3: Duplicate citations

answer = """
RAG retrieves relevant documents.
[Source: rag_overview.pdf, Page: 2]

RAG provides grounded answers.
[Source: rag_overview.pdf, Page: 2]
"""

result = manager.validate_citations(answer, sources)

assert len(result["verified_citations"]) == 1


# Test 4: Source without page number

answer = """
These notes explain the implementation.
[Source: notes.txt]
"""

result = manager.validate_citations(answer, sources)

assert len(result["verified_citations"]) == 1


# Test 5: Unique source extraction

unique_sources = manager.get_all_sources(
    sources + sources
)

assert len(unique_sources) == 3


# Test 6: Empty answer

result = manager.validate_citations("", sources)

assert result["answer"] == ""

assert result["verified_citations"] == []


print("Citation validation successful.")

print("\nAll citation tests passed!")

print("\nCITATION MANAGER TEST PASSED!")