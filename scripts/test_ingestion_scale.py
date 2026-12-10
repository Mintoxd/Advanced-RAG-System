import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.pipeline import IngestionPipeline


test_directory = Path("data/raw/validation_batch")

if test_directory.exists():
    shutil.rmtree(test_directory)

test_directory.mkdir(parents=True)

for i in range(100):
    file_path = test_directory / f"document_{i + 1:03}.txt"

    content = (
        f"Document Number {i + 1}\n"
        f"This is a unique test document.\n"
        f"It contains information about topic {i + 1}.\n"
    )

    file_path.write_text(content, encoding="utf-8")

shutil.copy2(
    test_directory / "document_001.txt",
    test_directory / "duplicate_document.txt"
)

(test_directory / "corrupted_document.docx").write_bytes(
    b"This is not a valid DOCX file."
)

try:
    pipeline = IngestionPipeline()

    results = pipeline.process_directory(test_directory)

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

    print("\nSCALE AND ERROR-HANDLING TEST PASSED!")

finally:
    shutil.rmtree(test_directory, ignore_errors=True)