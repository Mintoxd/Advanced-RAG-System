import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.reranking_config import RERANKING_CONFIG


print("\nRERANKING CONFIGURATION")
print("-" * 40)

for key, value in RERANKING_CONFIG.items():
    print(f"{key}: {value}")

assert RERANKING_CONFIG["candidate_top_k"] > RERANKING_CONFIG["final_top_k"]

assert RERANKING_CONFIG["enabled"] is True

print("\nRERANKING CONFIG TEST PASSED!")