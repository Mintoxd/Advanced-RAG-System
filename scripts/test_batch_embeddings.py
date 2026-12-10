import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embedding_engine import EmbeddingEngine


engine = EmbeddingEngine()

engine.batch_size = 2

sample_texts = [
    "Artificial Intelligence is transforming healthcare.",
    "Machine Learning enables computers to learn from data.",
    "Deep Learning uses neural networks.",
    "Renewable energy reduces dependence on fossil fuels.",
    "Solar panels convert sunlight into electricity."
]

print("\nTESTING BATCH EMBEDDING")

vectors = engine.embed_documents(sample_texts)

print("Input documents:", len(sample_texts))
print("Generated embeddings:", len(vectors))
print("Vector dimensions:", len(vectors[0]))

assert len(vectors) == len(sample_texts)
assert all(len(vector) == 3072 for vector in vectors)

print("\nBATCH EMBEDDING TEST PASSED!")