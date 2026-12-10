import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.semantic_chunker import SemanticChunkerEngine


sample_text = """
Artificial intelligence is transforming modern healthcare.
Machine learning algorithms help doctors identify diseases.
Deep learning models analyze medical images.
Computer vision assists in detecting tumors and abnormalities.

The global financial market experiences constant fluctuations.
Stock prices are influenced by economic conditions.
Investors analyze market trends before making decisions.
Inflation and interest rates affect investment strategies.

Renewable energy is becoming increasingly important.
Solar panels convert sunlight into electricity.
Wind turbines generate power using moving air.
Hydroelectric plants produce electricity from flowing water.
"""

chunker = SemanticChunkerEngine()
chunks = chunker.split_text(sample_text)

print("Original character count:", len(sample_text))
print("Total semantic chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print("Characters:", len(chunk))
    print("Content:", chunk)

assert len(chunks) >= 1
assert all(chunk.strip() for chunk in chunks)

print("\nSEMANTIC CHUNKING TEST PASSED!")