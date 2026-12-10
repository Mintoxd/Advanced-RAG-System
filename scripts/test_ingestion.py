import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pathlib import Path
import pymupdf
from docx import Document
from src.ingestion.loaders import load_document

TEST_DIR = Path("data/raw/test_samples")
TEST_DIR.mkdir(parents=True, exist_ok=True)

print("\nCreating sample documents...")

pdf = pymupdf.open()
page = pdf.new_page()
page.insert_text((72, 72), "This is a sample PDF document for Advanced RAG.")
pdf.save(TEST_DIR / "sample.pdf")
pdf.close()

docx = Document()
docx.add_paragraph("This is a sample DOCX document for Advanced RAG.")
docx.save(TEST_DIR / "sample.docx")

(TEST_DIR / "sample.txt").write_text(
    "This is a sample TXT document for Advanced RAG.",
    encoding="utf-8"
)

(TEST_DIR / "sample.md").write_text(
    "# Sample Markdown\n\nThis is a sample Markdown document for Advanced RAG.",
    encoding="utf-8"
)

print("Sample documents created!")

print("\nTesting Document Loaders...")

files = [
    "sample.pdf",
    "sample.docx",
    "sample.txt",
    "sample.md"
]

for filename in files:
    file_path = TEST_DIR / filename

    documents = load_document(file_path)

    assert documents, f"No content extracted from {filename}"

    print(f"\n{filename}")
    print("Extraction successful!")
    print("Content:", documents[0]["content"][:100])
    print("Metadata:", documents[0]["metadata"])

print("\nALL FOUR DOCUMENT LOADERS PASSED!")