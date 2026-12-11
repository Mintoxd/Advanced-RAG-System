import sys

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent)
)

from configs.generation_config import GENERATION_CONFIG


assert GENERATION_CONFIG["model"]
assert GENERATION_CONFIG["temperature"] == 0.2
assert GENERATION_CONFIG["max_output_tokens"] > 0
assert GENERATION_CONFIG["max_context_chunks"] > 0
assert GENERATION_CONFIG["include_sources"] is True

print("Generation configuration loaded successfully.")

print("\nConfiguration:")

for key, value in GENERATION_CONFIG.items():
    print(f"{key}: {value}")

print("\nGENERATION CONFIG TEST PASSED!")