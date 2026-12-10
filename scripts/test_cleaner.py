import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.cleaner import clean_text


sample_text = """
Artificial Intelligence


   is transforming    industries.


Machine Learning\tis a subset of AI.

"""

cleaned_text = clean_text(sample_text)

print("\nOriginal Text:")
print(repr(sample_text))

print("\nCleaned Text:")
print(repr(cleaned_text))

assert "\t" not in cleaned_text
assert "\n\n\n" not in cleaned_text
assert cleaned_text == cleaned_text.strip()

print("\nTEXT CLEANING TEST PASSED!")