"""Manual loader diagnostic; generated documents stay in a temporary folder."""

import sys

if __name__ == "__main__":
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
from docx import Document

from src.ingestion.loaders import load_document


def create_sample_documents(directory):
    """Create four small loader fixtures under the supplied directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    pdf_path = directory / "sample.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "This is a sample PDF document for Advanced RAG.")
        pdf.save(pdf_path)

    docx = Document()
    docx.add_paragraph("This is a sample DOCX document for Advanced RAG.")
    docx.save(directory / "sample.docx")

    (directory / "sample.txt").write_text(
        "This is a sample TXT document for Advanced RAG.", encoding="utf-8"
    )
    (directory / "sample.md").write_text(
        "# Sample Markdown\n\nThis is a sample Markdown document for Advanced RAG.",
        encoding="utf-8",
    )
    return [pdf_path, directory / "sample.docx", directory / "sample.txt", directory / "sample.md"]


def main():
    with TemporaryDirectory(prefix="advanced_rag_loader_test_") as temporary:
        test_directory = Path(temporary)
        files = create_sample_documents(test_directory)

        print("\nTesting Document Loaders...")
        for file_path in files:
            documents = load_document(file_path)
            assert documents, f"No content extracted from {file_path.name}"
            print(f"\n{file_path.name}")
            print("Extraction successful!")
            print("Content:", documents[0]["content"][:100])
            print("Metadata:", documents[0]["metadata"])

        print("\nALL FOUR DOCUMENT LOADERS PASSED!")


if __name__ == "__main__":
    main()
