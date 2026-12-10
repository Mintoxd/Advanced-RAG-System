import sys
import shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.pipeline import IngestionPipeline


sample_directory = Path("data/raw/test_samples")
duplicate_file = sample_directory / "zz_duplicate_sample.txt"

shutil.copy2(sample_directory / "sample.txt", duplicate_file)

try:
    pipeline = IngestionPipeline()

    results = pipeline.process_directory(sample_directory)

    print("\nINGESTION PIPELINE RESULTS")
    print("--------------------------")
    print("Successful files:", results["successful_files"])
    print("Duplicate files:", results["duplicate_files"])
    print("Empty files:", results["empty_files"])
    print("Failed files:", results["failed_files"])
    print("Total extracted documents:", len(results["processed_documents"]))

    print("\nPROCESSED DOCUMENTS")

    for document in results["processed_documents"]:
        print(
            document["metadata"]["filename"],
            "|",
            document["metadata"]["file_type"],
            "|",
            "Page:",
            document["metadata"]["page_number"]
        )

    print("\nERRORS:", results["errors"])

    assert results["successful_files"] >= 4
    assert results["duplicate_files"] == 1
    assert results["failed_files"] == 0
    assert len(results["processed_documents"]) >= 4

    print("\nINGESTION PIPELINE TEST PASSED!")

finally:
    duplicate_file.unlink(missing_ok=True)