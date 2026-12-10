from pathlib import Path

from src.ingestion.loaders import load_document, SUPPORTED_EXTENSIONS
from src.ingestion.cleaner import clean_text
from src.ingestion.metadata import extract_metadata, calculate_file_hash
from src.ingestion.duplicate_detector import DuplicateDetector


class IngestionPipeline:

    def __init__(self):
        self.duplicate_detector = DuplicateDetector()

    def process_file(self, file_path):
        file_path = Path(file_path)

        file_hash = calculate_file_hash(file_path)

        if self.duplicate_detector.is_duplicate(file_hash):
            return {
                "status": "duplicate",
                "filename": file_path.name,
                "documents": []
            }

        documents = load_document(file_path)

        for document in documents:
            document["content"] = clean_text(document["content"])

        documents = [
            document for document in documents
            if document["content"]
        ]

        if not documents:
            return {
                "status": "empty",
                "filename": file_path.name,
                "documents": []
            }

        enriched_documents = extract_metadata(file_path, documents)

        self.duplicate_detector.add_hash(file_hash)

        return {
            "status": "success",
            "filename": file_path.name,
            "documents": enriched_documents
        }

    def process_directory(self, directory_path):
        directory_path = Path(directory_path)

        results = {
            "processed_documents": [],
            "successful_files": 0,
            "duplicate_files": 0,
            "empty_files": 0,
            "failed_files": 0,
            "errors": []
        }

        files = [
            file for file in directory_path.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        for file_path in files:
            try:
                result = self.process_file(file_path)

                if result["status"] == "success":
                    results["successful_files"] += 1
                    results["processed_documents"].extend(result["documents"])

                elif result["status"] == "duplicate":
                    results["duplicate_files"] += 1

                elif result["status"] == "empty":
                    results["empty_files"] += 1

            except Exception as error:
                results["failed_files"] += 1
                results["errors"].append({
                    "filename": file_path.name,
                    "error": str(error)
                })

        return results