"""Document upload and status presentation for the Document Library."""

from pathlib import Path

import streamlit as st

from configs.application_config import APPLICATION_CONFIG


SUPPORTED_EXTENSIONS = APPLICATION_CONFIG["supported_extensions"]
MAX_UPLOAD_SIZE_BYTES = APPLICATION_CONFIG["max_upload_size_bytes"]
MAX_UPLOAD_FILES = APPLICATION_CONFIG["max_upload_files"]
MAX_AGGREGATE_UPLOAD_SIZE_BYTES = APPLICATION_CONFIG["max_aggregate_upload_size_bytes"]


def _format_size(size_bytes):
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def classify_upload_result(result):
    """Map service outcomes to concise user-facing labels and detail."""
    status = result.get("status")
    if status == "indexed":
        return "Successfully indexed", "success"
    if status == "duplicate":
        return "Duplicate detected", "info"
    if status == "unsupported":
        return "Unsupported file", "warning"
    if status in {"rejected", "empty"}:
        return "Upload rejected", "warning"
    return "Indexing failed", "error"


def _show_result(result):
    label, level = classify_upload_result(result)
    filename = result.get("filename", "Uploaded file")
    if level == "success":
        st.success(f"{filename}: {label} ({result.get('chunks_indexed', 0)} chunks)")
    elif level == "info":
        st.info(f"{filename}: {label}; this file is already indexed.")
    elif level == "warning":
        st.warning(f"{filename}: {label}. Check the file type and contents.")
    else:
        st.error(f"{filename}: {label}. The service could not complete indexing.")


def _process_file(service, uploaded_file):
    filename = uploaded_file.name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return {"filename": filename, "status": "unsupported"}
    if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
        return {"filename": filename, "status": "rejected"}

    try:
        result = service.ingest_upload(filename, uploaded_file.getvalue())
        result.setdefault("filename", filename)
        return result
    except ValueError:
        return {"filename": filename, "status": "rejected"}
    except Exception:
        # Do not expose backend exceptions, tracebacks, or configuration values.
        return {"filename": filename, "status": "failed"}


def _render_document_inventory(service):
    st.markdown("#### Indexed documents")
    try:
        inventory = service.get_document_inventory()
    except Exception:
        st.warning("Indexed documents are temporarily unavailable.")
        return

    if not inventory:
        st.info("No indexed documents yet. Upload a document to get started.")
        return

    rows = []
    for index, document in enumerate(inventory, start=1):
        filename = document.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            filename = f"Unnamed document {index}"
        file_type = document.get("file_type")
        if not isinstance(file_type, str) or not file_type.strip():
            file_type = "Unavailable"
        rows.append({
            "Document": filename,
            "Indexed chunks": document.get("chunk_count", 0),
            "File type": file_type,
            "Status": "Indexed",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_document_library(service, service_ready=True):
    st.title("Document Library")
    st.caption("Add documents to your private application collection.")
    if not service_ready or service.degraded:
        st.warning("Uploads are unavailable while the document service is degraded.")
        return

    maximum_megabytes = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
    aggregate_megabytes = MAX_AGGREGATE_UPLOAD_SIZE_BYTES / (1024 * 1024)
    st.markdown(
        f"Upload PDF, DOCX, TXT, or Markdown files. Maximum size: "
        f"{maximum_megabytes:g} MB per file, {MAX_UPLOAD_FILES} files per "
        f"submission, and {aggregate_megabytes:g} MB total."
    )
    selected_files = st.file_uploader(
        "Choose documents",
        type=[extension.lstrip(".") for extension in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key="document_library_uploads",
        max_upload_size=max(1, int((MAX_UPLOAD_SIZE_BYTES + 1024 * 1024 - 1) // (1024 * 1024))),
    )

    if selected_files:
        st.markdown("#### Selected files")
        for uploaded_file in selected_files:
            st.write(f"**{uploaded_file.name}** | {_format_size(uploaded_file.size)}")

    if st.button(
        "Upload and index documents",
        type="primary",
        disabled=not selected_files,
        key="document_library_submit",
    ):
        try:
            with st.spinner("Validating and indexing selected documents..."):
                results = service.ingest_upload_batch(selected_files)
            st.session_state["document_library_results"] = results
            st.session_state["document_library_submission_count"] = (
                st.session_state.get("document_library_submission_count", 0) + 1
            )
        except ValueError as error:
            st.warning(f"Upload batch rejected before ingestion: {error}")

    _render_document_inventory(service)

    for result in st.session_state.get("document_library_results", []):
        _show_result(result)
