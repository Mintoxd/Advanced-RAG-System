from pathlib import Path
from src.ingestion.loaders import SUPPORTED_EXTENSIONS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APPLICATION_CONFIG = {
    "collection_name": "advanced_rag_documents",
    "upload_directory": PROJECT_ROOT / "data" / "uploads",
    "recovery_journal_path": (
        PROJECT_ROOT / "data" / "application" / "indexing_recovery.json"
    ),
    "max_upload_size_bytes": 25 * 1024 * 1024,
    "max_upload_files": 10,
    "max_aggregate_upload_size_bytes": 100 * 1024 * 1024,
    "supported_extensions": frozenset(SUPPORTED_EXTENSIONS),
    "chunking_strategy": "recursive",
}
