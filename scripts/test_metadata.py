import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.loaders import load_document
from src.ingestion.metadata import extract_metadata


file_path = Path("data/raw/test_samples/sample.txt")

documents = load_document(file_path)
enriched_documents = extract_metadata(file_path, documents)

print("\nEXTRACTED METADATA:")

for document in enriched_documents:
    for key, value in document["metadata"].items():
        print(f"{key}: {value}")

assert enriched_documents
assert enriched_documents[0]["metadata"]["document_id"]
assert enriched_documents[0]["metadata"]["file_hash"]
assert enriched_documents[0]["metadata"]["file_size_bytes"] > 0
assert enriched_documents[0]["metadata"]["upload_timestamp"]
assert enriched_documents[0]["metadata"]["extraction_status"] == "success"

print("\nMETADATA EXTRACTION TEST PASSED!")