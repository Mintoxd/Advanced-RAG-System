from src.chunking.fixed_chunker import FixedChunker
from src.chunking.recursive_chunker import RecursiveChunker
from src.chunking.semantic_chunker import SemanticChunkerEngine
from src.chunking.chunk_metadata import add_chunk_metadata


class ChunkingPipeline:

    def __init__(self, strategy="recursive"):

        self.strategy = strategy

        if strategy == "fixed":
            self.chunker = FixedChunker()

        elif strategy == "recursive":
            self.chunker = RecursiveChunker()

        elif strategy == "semantic":
            self.chunker = SemanticChunkerEngine()

        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")

    def process_document(self, document):

        text = document["content"]
        document_metadata = document["metadata"]

        chunks = self.chunker.split_text(text)

        enriched_chunks = add_chunk_metadata(
            chunks,
            document_metadata,
            self.strategy
        )

        return enriched_chunks

    def process_documents(self, documents):

        all_chunks = []

        for document in documents:
            chunks = self.process_document(document)
            all_chunks.extend(chunks)

        return all_chunks