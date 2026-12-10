from configs.chunking_config import CHUNKING_CONFIG


class FixedChunker:

    def __init__(self):
        config = CHUNKING_CONFIG["fixed"]

        self.chunk_size = config["chunk_size"]
        self.chunk_overlap = config["chunk_overlap"]

    def split_text(self, text):
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunks.append(chunk)

            start += self.chunk_size - self.chunk_overlap

        return chunks