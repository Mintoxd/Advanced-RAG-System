import os

from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from configs.chunking_config import CHUNKING_CONFIG

load_dotenv()


class SemanticChunkerEngine:

    def __init__(self):
        config = CHUNKING_CONFIG["semantic"]

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL")
        )

        self.splitter = SemanticChunker(
            embeddings=self.embeddings,
            breakpoint_threshold_type=config["breakpoint_threshold_type"],
            breakpoint_threshold_amount=config["breakpoint_threshold_amount"]
        )

    def split_text(self, text):
        if not text or not text.strip():
            return []

        return self.splitter.split_text(text)