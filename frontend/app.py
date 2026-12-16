"""Streamlit entry point for the local Advanced RAG application."""

import atexit
import logging
import threading

import streamlit as st

from frontend.components.document_library import render_document_library
from frontend.components.chat_interface import render_chat_interface
from frontend.components.evaluation_dashboard import render_evaluation_dashboard
from frontend.components.sidebar import render_navigation
from frontend.services.application_service import ApplicationService


_lifecycle_lock = threading.RLock()
_active_application_service = None
_pending_application_services = []
_logger = logging.getLogger(__name__)


def _remember_pending(service):
    if not any(item is service for item in _pending_application_services):
        _pending_application_services.append(service)


def _forget_service(service):
    global _active_application_service
    _pending_application_services[:] = [
        item for item in _pending_application_services if item is not service
    ]
    if _active_application_service is service:
        _active_application_service = None


def _close_cached_application_service(service):
    """Close a released cache value, retaining it for retry on failure."""
    global _active_application_service
    with _lifecycle_lock:
        if service is None:
            return
        try:
            service.close()
        except Exception as error:
            _remember_pending(service)
            _logger.error(
                "ApplicationService cache release failed (%s). Cleanup is pending.",
                type(error).__name__,
            )
            return
        _forget_service(service)


def _retry_pending_application_services():
    failures = []
    for service in tuple(_pending_application_services):
        try:
            service.close()
        except Exception as error:
            failures.append(error)
            _logger.error(
                "Pending ApplicationService cleanup failed (%s).",
                type(error).__name__,
            )
        else:
            _forget_service(service)
    if failures:
        raise RuntimeError(
            "Previous application resources could not be closed; no replacement was created."
        ) from failures[0]


def _shutdown_application_services():
    """Best-effort process shutdown cleanup; forced termination may skip this."""
    global _active_application_service
    with _lifecycle_lock:
        services = []
        if _active_application_service is not None:
            services.append(_active_application_service)
        services.extend(_pending_application_services)
        unique_services = []
        for service in services:
            if not any(item is service for item in unique_services):
                unique_services.append(service)

        for service in unique_services:
            try:
                service.close()
            except Exception as error:
                _remember_pending(service)
                _logger.error(
                    "ApplicationService shutdown cleanup failed (%s).",
                    type(error).__name__,
                )
            else:
                _forget_service(service)


atexit.register(_shutdown_application_services)


@st.cache_resource(
    show_spinner=False, on_release=_close_cached_application_service
)
def _get_cached_application_service():
    """Create one shared service; page-specific code controls initialization."""
    global _active_application_service
    with _lifecycle_lock:
        _retry_pending_application_services()
        service = ApplicationService()
        _active_application_service = service
        return service


def get_application_service(initialize=True):
    """Return the process-wide service and optionally initialize its RAG state."""
    try:
        service = _get_cached_application_service()
    except Exception:
        return None, False

    degraded = bool(getattr(service, "degraded", False))
    if initialize and not getattr(service, "initialized", False) and not degraded:
        try:
            service.initialize()
        except Exception:
            # Keep the degraded instance cached to avoid overlapping local clients.
            return service, False
        degraded = bool(getattr(service, "degraded", False))

    if initialize:
        ready = bool(getattr(service, "initialized", False)) and not degraded
    else:
        # Historical evaluation reports do not require application initialization;
        # the lifecycle lock is still available for an explicitly started run.
        ready = not degraded
    return service, ready


def _render_dashboard(service):
    st.title("Your knowledge workspace")
    st.caption("A clear view of your indexed application documents.")
    try:
        statistics = service.get_dashboard_statistics()
    except Exception:
        st.error(
            "Dashboard statistics are unavailable because the document service "
            "is not ready. Resolve the storage issue and restart the application."
        )
        return

    document_count = statistics["document_count"]
    document_value = (
        f"{document_count:,}" if document_count is not None else "Unavailable"
    )
    cards = [
        ("Indexed documents", document_value),
        ("Indexed chunks", f"{statistics['chunk_count']:,}"),
        ("Application collection", statistics["collection_name"]),
        ("Service status", "Ready"),
        ("Supported formats", str(statistics["supported_format_count"])),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(cards):
        with columns[index % len(columns)]:
            st.metric(label, value)
    if document_count is None:
        st.caption(
            "Document count is unavailable because one or more indexed chunks "
            "lack persistent file identity metadata."
        )


def _service_initialization_error_message(service):
    reason = getattr(service, "degraded_reason", None) or ""
    if "already accessed by another instance of qdrant client" in reason.lower():
        return (
            "Local Qdrant storage is already in use by another application process. "
            "Close the other Streamlit instance using this storage, then retry."
        )
    return (
        "The document service could not be initialized. Uploads and queries are "
        "disabled to protect the indexed collection. Check local storage and the "
        "server configuration, then restart the application."
    )


def main():
    st.set_page_config(
        page_title="Advanced RAG System",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stMetric"] {
            background: #f3f6fa; border: 1px solid #d8e0e9;
            border-radius: 12px; padding: 1rem 1.1rem;
        }
        [data-testid="stChatMessage"] {
            background: #f7f9fc; border: 1px solid #e1e7ee;
            border-radius: 12px; padding: 0.75rem 1rem;
        }
        div[data-testid="stButton"] > button {
            background: #173b67; color: #ffffff;
            border: 1px solid #173b67;
        }
        div[data-testid="stButton"] > button:hover {
            background: #102c4f; color: #ffffff;
            border-color: #102c4f;
        }
        div[data-testid="stButton"] > button:focus-visible {
            outline: 3px solid #6b9ed1; outline-offset: 2px;
        }
        div[data-testid="stButton"] > button:disabled {
            background: #e1e6ec; color: #4b5563;
            border-color: #cbd3dc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("Advanced RAG System")

    page = render_navigation()
    if page == "Evaluation":
        service, service_ready = get_application_service(initialize=False)
        render_evaluation_dashboard(
            application_service=service,
            application_service_ready=service_ready,
        )
        return

    service, service_ready = get_application_service()
    if service is None:
        st.error(_service_initialization_error_message(None))
        return
    if not service_ready or service.degraded:
        st.error(_service_initialization_error_message(service))

    if page == "Dashboard":
        _render_dashboard(service)
    elif page == "Document Library":
        render_document_library(service, service_ready=service_ready)
    elif page == "AI Chat":
        render_chat_interface(service, service_ready=service_ready)


if __name__ == "__main__":
    main()
