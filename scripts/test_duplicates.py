import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.loaders import load_document
from src.ingestion.metadata import extract_metadata
from src.ingestion.duplicate_detector import DuplicateDetector


file_path = Path("data/raw/test_samples/sample.txt")

documents = load_document(file_path)
enriched_documents = extract_metadata(file_path, documents)

detector = DuplicateDetector()

file_hash = enriched_documents[0]["metadata"]["file_hash"]

first_check = detector.is_duplicate(file_hash)

if not first_check:
    detector.add_hash(file_hash)

second_check = detector.is_duplicate(file_hash)

print("First upload duplicate:", first_check)
print("Second upload duplicate:", second_check)

assert first_check is False
assert second_check is True

print("\nDUPLICATE DETECTION TEST PASSED!")