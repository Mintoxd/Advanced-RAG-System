import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.fixed_chunker import FixedChunker


sample_text = (
    "Artificial Intelligence is transforming industries. "
    "Machine Learning enables systems to learn from data. "
    "Deep Learning uses neural networks to identify patterns. "
) * 30

chunker = FixedChunker()
chunks = chunker.split_text(sample_text)

print("Original character count:", len(sample_text))
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Characters:", len(chunk))
    print("Preview:", chunk[:100])

assert len(chunks) > 1
assert all(len(chunk) <= 1000 for chunk in chunks)
assert chunks[0][800:] == chunks[1][:200]

print("\nFIXED CHUNKING TEST PASSED!")