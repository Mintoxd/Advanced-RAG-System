import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embeddings.embedding_engine import EmbeddingEngine


engine = EmbeddingEngine()

sample_text = (
    "Artificial Intelligence is transforming healthcare "
    "through machine learning and medical image analysis."
)

print("\nTESTING SINGLE TEXT EMBEDDING")

vector = engine.embed_text(sample_text)

print("Vector dimensions:", len(vector))
print("First five values:", vector[:5])

assert len(vector) == 3072
assert all(isinstance(value, (int, float)) for value in vector)

print("\nEMBEDDING ENGINE TEST PASSED!")