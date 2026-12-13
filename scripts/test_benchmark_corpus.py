import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pipeline import IngestionPipeline


def test_benchmark_corpus():

    corpus_directory = (
        PROJECT_ROOT / "data" / "raw" / "benchmark_corpus"
    )

    if not corpus_directory.exists():
        raise FileNotFoundError(
            f"Benchmark corpus directory not found: {corpus_directory}"
        )

    pdf_files = list(corpus_directory.glob("*.pdf"))

    print(f"\nPDF files found: {len(pdf_files)}")

    if len(pdf_files) != 10:
        raise AssertionError(
            f"Expected 10 PDF files, found {len(pdf_files)}"
        )

    pipeline = IngestionPipeline()

    results = pipeline.process_directory(corpus_directory)

    print("\n========== CORPUS VALIDATION ==========")

    print(f"Successful files: {results['successful_files']}")
    print(f"Duplicate files: {results['duplicate_files']}")
    print(f"Empty files: {results['empty_files']}")
    print(f"Failed files: {results['failed_files']}")

    print(
        f"Extracted pages: "
        f"{len(results['processed_documents'])}"
    )

    if results["errors"]:

        print("\nErrors:")

        for error in results["errors"]:
            print(error)

    if results["successful_files"] != 10:
        raise AssertionError(
            "Not all 10 PDF files were processed successfully."
        )

    if not results["processed_documents"]:
        raise AssertionError("No document content was extracted.")

    print("\n========== FILE SUMMARY ==========")

    filenames = set()

    for document in results["processed_documents"]:
        filenames.add(document["metadata"]["filename"])

    for filename in sorted(filenames):
        print(f"✓ {filename}")

    print("\nBENCHMARK CORPUS VALIDATION PASSED!")

    return results


if __name__ == "__main__":

    test_benchmark_corpus()