import pymupdf
import pytest
from docx import Document
from zipfile import BadZipFile

from frontend.services.application_service import ApplicationService
from src.chunking.pipeline import ChunkingPipeline
from src.ingestion.loaders import SUPPORTED_EXTENSIONS, load_document
from src.ingestion.pipeline import IngestionPipeline


def create_pdf(path, page_texts):
    with pymupdf.open() as pdf:
        for text in page_texts:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf.save(path)


def create_docx(path, paragraphs):
    document = Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    document.save(path)


def test_pdf_extraction_preserves_text_and_page_boundaries(tmp_path):
    path = tmp_path / "multi-page.pdf"
    create_pdf(path, ["First page extraction marker.", "Second page extraction marker."])

    documents = load_document(path)

    assert [document["metadata"]["page_number"] for document in documents] == [1, 2]
    assert all(document["metadata"]["filename"] == path.name for document in documents)
    assert all(document["metadata"]["file_type"] == "PDF" for document in documents)
    assert "First page extraction marker." in documents[0]["content"]
    assert "Second page extraction marker." in documents[1]["content"]


def test_textless_pdf_returns_no_documents(tmp_path):
    path = tmp_path / "blank.pdf"
    create_pdf(path, [""])

    assert load_document(path) == []


def test_malformed_pdf_error_propagates(tmp_path):
    path = tmp_path / "corrupted.pdf"
    path.write_bytes(b"not a PDF document")

    with pytest.raises(pymupdf.FileDataError):
        load_document(path)


def test_missing_pdf_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_document(tmp_path / "missing.pdf")


def test_docx_extraction_combines_nonempty_paragraphs_and_preserves_metadata(
    tmp_path,
):
    path = tmp_path / "paragraphs.docx"
    create_docx(path, ["First paragraph marker.", "", "Second paragraph marker."])

    documents = load_document(path)

    assert len(documents) == 1
    extracted = documents[0]
    assert "First paragraph marker." in extracted["content"]
    assert "Second paragraph marker." in extracted["content"]
    assert extracted["content"].index("First paragraph marker.") < extracted["content"].index(
        "Second paragraph marker."
    )
    assert extracted["metadata"] == {
        "filename": path.name,
        "file_type": "DOCX",
        "page_number": None,
    }


def test_empty_docx_returns_no_documents(tmp_path):
    path = tmp_path / "empty.docx"
    create_docx(path, [])

    assert load_document(path) == []


def test_malformed_docx_error_propagates(tmp_path):
    path = tmp_path / "corrupted.docx"
    path.write_bytes(b"not a DOCX package")

    with pytest.raises(BadZipFile):
        load_document(path)


def test_missing_docx_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        load_document(tmp_path / "missing.docx")


@pytest.mark.parametrize("extension", ["pdf", "docx"])
def test_upload_validation_accepts_existing_pdf_and_docx_extensions(
    tmp_path, extension
):
    service = ApplicationService(
        upload_directory=tmp_path / "uploads",
        recovery_journal_path=tmp_path / "application" / "journal.json",
    )
    filename, content = service._validate_upload(f"valid.{extension}", b"fixture")

    assert f".{extension}" in SUPPORTED_EXTENSIONS
    assert filename == f"valid.{extension}"
    assert content == b"fixture"
    assert not service.upload_directory.exists()


@pytest.mark.parametrize("extension", ["pdf", "docx"])
def test_extracted_pdf_and_docx_flow_through_ingestion_and_chunking(
    tmp_path, extension
):
    path = tmp_path / f"integrated.{extension}"
    if extension == "pdf":
        create_pdf(path, [
            "PDF page one extraction marker. " * 80,
            "PDF page two extraction marker. " * 80,
        ])
    else:
        create_docx(path, [
            "DOCX paragraph one extraction marker. " * 80,
            "DOCX paragraph two extraction marker. " * 80,
        ])

    result = IngestionPipeline().process_file(path)

    assert result["status"] == "success"
    assert result["filename"] == path.name
    assert result["documents"]
    file_hashes = {item["metadata"]["file_hash"] for item in result["documents"]}
    document_ids = {item["metadata"]["document_id"] for item in result["documents"]}
    assert len(file_hashes) == 1
    assert len(document_ids) == 1
    assert all(item["metadata"]["filename"] == path.name for item in result["documents"])
    assert all(item["metadata"]["extraction_status"] == "success" for item in result["documents"])

    chunks = ChunkingPipeline(strategy="recursive").process_documents(result["documents"])

    assert chunks
    assert all(chunk["metadata"]["document_id"] in document_ids for chunk in chunks)
    assert all(chunk["metadata"]["file_hash"] in file_hashes for chunk in chunks)
    combined_chunks = "\n".join(chunk["content"] for chunk in chunks)
    if extension == "pdf":
        assert "PDF page one extraction marker." in combined_chunks
        assert "PDF page two extraction marker." in combined_chunks
        assert {chunk["metadata"]["page_number"] for chunk in chunks} == {1, 2}
    else:
        assert "DOCX paragraph one extraction marker." in combined_chunks
        assert "DOCX paragraph two extraction marker." in combined_chunks
        assert all(chunk["metadata"]["page_number"] is None for chunk in chunks)


@pytest.mark.parametrize("extension", ["pdf", "docx"])
def test_empty_pdf_and_docx_are_reported_empty_without_partial_records(
    tmp_path, extension
):
    path = tmp_path / f"empty.{extension}"
    if extension == "pdf":
        create_pdf(path, [""])
    else:
        create_docx(path, [])

    pipeline = IngestionPipeline()
    result = pipeline.process_file(path)

    assert result == {"status": "empty", "filename": path.name, "documents": []}
    assert pipeline.duplicate_detector.processed_hashes == set()


@pytest.mark.parametrize(
    "extension, content",
    [("pdf", b"broken PDF"), ("docx", b"broken DOCX package")],
)
def test_malformed_pdf_and_docx_fail_directory_ingestion_without_partial_records(
    tmp_path, extension, content
):
    path = tmp_path / f"corrupted.{extension}"
    path.write_bytes(content)

    pipeline = IngestionPipeline()
    results = pipeline.process_directory(tmp_path)

    assert results["failed_files"] == 1
    assert results["successful_files"] == 0
    assert results["processed_documents"] == []
    assert results["errors"][0]["filename"] == path.name
    assert results["errors"][0]["error"]
    assert pipeline.duplicate_detector.processed_hashes == set()
