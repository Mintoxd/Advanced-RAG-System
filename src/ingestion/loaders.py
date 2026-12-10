from pathlib import Path
import pymupdf
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_pdf(file_path):
    documents = []

    with pymupdf.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            if text.strip():
                documents.append({
                    "content": text,
                    "metadata": {
                        "filename": Path(file_path).name,
                        "file_type": "PDF",
                        "page_number": page_number
                    }
                })

    return documents


def load_docx(file_path):
    document = Document(file_path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    tables = []

    for table in document.tables:
        for row in table.rows:
            tables.append(" | ".join(cell.text for cell in row.cells))

    content = "\n".join(paragraphs + tables)

    if not content.strip():
        return []

    return [{
        "content": content,
        "metadata": {
            "filename": Path(file_path).name,
            "file_type": "DOCX",
            "page_number": None
        }
    }]


def load_text(file_path):
    content = Path(file_path).read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    if not content.strip():
        return []

    return [{
        "content": content,
        "metadata": {
            "filename": Path(file_path).name,
            "file_type": Path(file_path).suffix[1:].upper(),
            "page_number": None
        }
    }]


def load_document(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {extension}")

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    elif extension in {".txt", ".md"}:
        return load_text(file_path)