import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.benchmark_sources import BENCHMARK_SOURCES
from src.evaluation.benchmark_validation import load_benchmark_documents


COLLECTION_NAME = "advanced_rag_benchmark"


def main():
    print("\n" + "=" * 60)
    print("BENCHMARK DOCUMENT LOADING TEST")
    print("=" * 60)

    print("\nLoading all benchmark documents...")
    documents = load_benchmark_documents(COLLECTION_NAME)
    print(f"\nTotal documents loaded: {len(documents)}")

    if not documents:
        raise AssertionError("No benchmark documents were loaded.")

    print("\nChecking document structure...")
    sample = documents[0]
    assert "id" in sample
    assert "content" in sample
    assert "metadata" in sample
    assert sample["content"].strip()
    assert isinstance(sample["metadata"], dict)
    print("Document structure is valid.")

    print("\nChecking source distribution...")
    source_counts = {}
    for document in documents:
        metadata = document["metadata"]
        filename = metadata.get(
            "filename",
            metadata.get("source_filename", "Unknown")
        )
        source_counts[filename] = source_counts.get(filename, 0) + 1

    for filename, count in sorted(source_counts.items()):
        print(f"{filename}: {count} chunks")

    print("\nSample document:")
    print("ID:", sample["id"])
    print("Metadata:", sample["metadata"])
    print("Content preview:")
    print(sample["content"][:300])

    expected_sources = set(BENCHMARK_SOURCES)
    actual_sources = set(source_counts)
    assert actual_sources == expected_sources, (
        f"Benchmark source mismatch. Missing: "
        f"{sorted(expected_sources - actual_sources)}; unexpected: "
        f"{sorted(actual_sources - expected_sources)}."
    )
    assert all(count > 0 for count in source_counts.values())
    assert sum(source_counts.values()) == len(documents), (
        "Per-source chunk counts do not match the loaded document count."
    )

    print("\n" + "=" * 60)
    print("BENCHMARK DOCUMENT LOADING TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
