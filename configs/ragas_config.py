import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")


RAGAS_CONFIG = {
    "llm_model": os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ),

    "embedding_model": os.getenv(
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-2"
    ),

    "temperature": 0.0,

    "timeout": 120,

    "max_retries": 2
}