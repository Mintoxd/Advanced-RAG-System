import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.retrieval_config import RETRIEVAL_CONFIG


print("\nRETRIEVAL CONFIGURATION")
print("----------------------")

for strategy, settings in RETRIEVAL_CONFIG.items():
    print(f"\n{strategy.upper()}")

    for key, value in settings.items():
        print(f"{key}: {value}")

assert RETRIEVAL_CONFIG["dense"]["top_k"] == 10
assert RETRIEVAL_CONFIG["bm25"]["top_k"] == 10
assert RETRIEVAL_CONFIG["hybrid"]["final_top_k"] == 5
assert RETRIEVAL_CONFIG["hybrid"]["rrf_constant"] == 60
assert RETRIEVAL_CONFIG["metadata_filter"]["enabled"] is True

print("\nRETRIEVAL CONFIGURATION TEST PASSED!")