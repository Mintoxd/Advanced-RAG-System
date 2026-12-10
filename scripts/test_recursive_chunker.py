import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.recursive_chunker import RecursiveChunker


sample_text = """
Artificial Intelligence is transforming healthcare.

Machine Learning enables computers to learn patterns from data.
It is widely used in medical diagnosis and prediction.

Deep Learning uses neural networks to identify complex patterns.
Convolutional Neural Networks are particularly useful for medical imaging.

Natural Language Processing helps computers understand human language.
It is used in medical chatbots and automated report analysis.
""" * 15

chunker = RecursiveChunker()
chunks = chunker.split_text(sample_text)

print("Original character count:", len(sample_text))
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Characters:", len(chunk))
    print("Preview:", chunk[:120])

assert len(chunks) > 1
assert all(len(chunk) <= 1000 for chunk in chunks)
assert all(chunk.strip() for chunk in chunks)

print("\nRECURSIVE CHUNKING TEST PASSED!")