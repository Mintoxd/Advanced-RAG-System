import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.embedding_config import EMBEDDING_CONFIG


print("\nEMBEDDING CONFIGURATION")
print("-----------------------")

for key, value in EMBEDDING_CONFIG.items():
    print(f"{key}: {value}")

assert EMBEDDING_CONFIG["model"]
assert EMBEDDING_CONFIG["dimensions"] == 3072
assert EMBEDDING_CONFIG["batch_size"] == 100
assert EMBEDDING_CONFIG["collection_name"] == "advanced_rag_documents"
assert EMBEDDING_CONFIG["distance_metric"] == "cosine"

print("\nEMBEDDING CONFIGURATION TEST PASSED!")