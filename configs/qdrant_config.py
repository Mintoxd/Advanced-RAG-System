from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QDRANT_CONFIG = {
    "storage_path": str(PROJECT_ROOT / "data" / "qdrant_storage"),
    "collection_name": "advanced_rag_documents",
    "vector_size": 3072,
    "distance_metric": "cosine"
}