import os
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_CONFIG = {
    "model": os.getenv("GEMINI_EMBEDDING_MODEL"),
    "dimensions": 3072,
    "batch_size": 100,
    "collection_name": "advanced_rag_documents",
    "distance_metric": "cosine"
}