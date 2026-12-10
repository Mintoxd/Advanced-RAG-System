import hashlib
import uuid
from pathlib import Path
from datetime import datetime, timezone


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def extract_metadata(file_path, documents):
    file_path = Path(file_path)

    document_id = str(uuid.uuid4())
    file_hash = calculate_file_hash(file_path)
    file_size = file_path.stat().st_size
    upload_timestamp = datetime.now(timezone.utc).isoformat()

    enriched_documents = []

    for document in documents:
        metadata = {
            **document["metadata"],
            "document_id": document_id,
            "file_hash": file_hash,
            "file_size_bytes": file_size,
            "upload_timestamp": upload_timestamp,
            "extraction_status": "success"
        }

        enriched_documents.append({
            "content": document["content"],
            "metadata": metadata
        })

    return enriched_documents