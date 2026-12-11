import os

from dotenv import load_dotenv

load_dotenv()


GENERATION_CONFIG = {

    "model": os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    ),

    "temperature": 0.2,

    "max_output_tokens": 2048,

    "top_p": 0.9,

    "top_k": 40,

    "max_context_chunks": 5,

    "max_context_characters": 20000,

    "include_sources": True,

    "streaming": False

}