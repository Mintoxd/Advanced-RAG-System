"""Manual ingestion scale/error test using an owned temporary directory."""

import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.pipeline import IngestionPipeline


def _populate_validation_corpus(test_directory):
    test_directory = Path(test_directory)
    for index in range(100):
        file_path = test_directory / f"document_{index + 1:03}.txt"
        content = (
            f"Document Number {index + 1}\n"
            "This is a unique test document.\n"
            f"It contains information about topic {index + 1}.\n"
        )
        file_path.write_text(content, encoding="utf-8")

    shutil.copy2(
        test_directory / "document_001.txt",
        test_directory / "duplicate_document.txt",
    )
    (test_directory / "corrupted_document.docx").write_bytes(
        b"This is not a valid DOCX file."
    )


def run_scale_test(temporary_directory_factory=None, pipeline_factory=None):
    temporary_directory_factory = (
        temporary_directory_factory or tempfile.TemporaryDirectory
    )
    pipeline_factory = pipeline_factory or IngestionPipeline

    with temporary_directory_factory(
        prefix="advanced_rag_ingestion_scale_"
    ) as temporary_path:
        test_directory = Path(temporary_path).resolve()
        _populate_validation_corpus(test_directory)
        results = pipeline_factory().process_directory(test_directory)

        print("\nSCALE AND ERROR-HANDLING TEST")
        print("-----------------------------")
        print("Successful files:", results["successful_files"])
        print("Duplicate files:", results["duplicate_files"])
        print("Empty files:", results["empty_files"])
        print("Failed files:", results["failed_files"])
        print("Extracted documents:", len(results["processed_documents"]))

        print("\nERROR DETAILS:")
        for error in results["errors"]:
            print(error)

        assert results["successful_files"] == 100
        assert results["duplicate_files"] == 1
        assert results["failed_files"] == 1
        assert results["empty_files"] == 0
        assert len(results["processed_documents"]) == 100
        return results


def main():
    run_scale_test()


if __name__ == "__main__":
    main()
