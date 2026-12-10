from langchain_text_splitters import RecursiveCharacterTextSplitter
from configs.chunking_config import CHUNKING_CONFIG


class RecursiveChunker:

    def __init__(self):
        config = CHUNKING_CONFIG["recursive"]

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            separators=config["separators"],
            length_function=len
        )

    def split_text(self, text):
        if not text or not text.strip():
            return []

        return self.splitter.split_text(text)