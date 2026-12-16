from types import SimpleNamespace
import threading
import time

import pytest

from frontend.components.document_library import classify_upload_result
import frontend.app as app_module


def test_application_service_is_cached_and_reused(monkeypatch):
    created = []

    class FakeService:
        def __init__(self):
            self.initialize_calls = 0
            self.initialized = False
            self.degraded = False
            self.close_calls = 0
            created.append(self)

        def initialize(self):
            self.initialize_calls += 1
            self.initialized = True

        def close(self):
            self.close_calls += 1

    app_module._get_cached_application_service.clear()
    monkeypatch.setattr(app_module, "ApplicationService", FakeService)
    try:
        first, ready_first = app_module.get_application_service()
        second, ready_second = app_module.get_application_service()
        assert first is second
        assert ready_first is ready_second is True
        assert len(created) == 1
        assert created[0].initialize_calls == 1
    finally:
        app_module._get_cached_application_service.clear()
        app_module._shutdown_application_services()


def test_service_initialization_failure_is_cached_without_sensitive_error(
    monkeypatch,
):
    class BrokenService:
        initialized = False
        degraded = False

        def initialize(self):
            self.degraded = True
            raise RuntimeError("private API credential detail")

        def close(self):
            pass

    monkeypatch.setattr(app_module, "ApplicationService", BrokenService)
    app_module._get_cached_application_service.clear()
    try:
        service, ready = app_module.get_application_service()
        assert ready is False
        assert service.degraded is True
    finally:
        app_module._get_cached_application_service.clear()
        app_module._shutdown_application_services()


def test_cache_release_closes_cached_application_service(monkeypatch):
    created = []

    class FakeService:
        initialized = False
        degraded = False

        def __init__(self):
            self.close_calls = 0
            created.append(self)

        def initialize(self):
            self.initialized = True

        def close(self):
            self.close_calls += 1

    monkeypatch.setattr(app_module, "ApplicationService", FakeService)
    app_module._get_cached_application_service.clear()
    _, ready = app_module.get_application_service()
    assert ready

    app_module._get_cached_application_service.clear()

    assert created[0].close_calls == 1
    assert app_module._active_application_service is None


def test_pending_cleanup_retries_before_replacement_and_blocks_if_still_open(
    monkeypatch,
):
    events = []
    created = []

    class FakeService:
        initialized = False
        degraded = False

        def __init__(self):
            self.close_calls = 0
            created.append(self)
            events.append("construct")

        def initialize(self):
            self.initialized = True

        def close(self):
            self.close_calls += 1
            events.append(f"close-{len(created)}-{self.close_calls}")
            if len(created) == 1 and self.close_calls < 3:
                raise RuntimeError("simulated close failure")

    monkeypatch.setattr(app_module, "ApplicationService", FakeService)
    app_module._get_cached_application_service.clear()
    first, _ = app_module.get_application_service()

    app_module._get_cached_application_service.clear()
    assert first in app_module._pending_application_services

    blocked, ready = app_module.get_application_service()
    assert blocked is None
    assert ready is False
    assert len(created) == 1

    replacement, ready = app_module.get_application_service()
    assert ready is True
    assert replacement is created[1]
    assert first.close_calls == 3
    construct_indexes = [
        index for index, event in enumerate(events) if event == "construct"
    ]
    assert events.index("close-1-3") < construct_indexes[-1]

    app_module._get_cached_application_service.clear()
    app_module._shutdown_application_services()


def test_shutdown_attempts_all_services_and_retains_failed_cleanup(monkeypatch):
    class FakeService:
        def __init__(self, fail=False):
            self.fail = fail
            self.close_calls = 0

        def close(self):
            self.close_calls += 1
            if self.fail and self.close_calls == 1:
                raise RuntimeError("simulated close failure")

    active = FakeService(fail=True)
    pending = FakeService()
    monkeypatch.setattr(app_module, "_active_application_service", active)
    monkeypatch.setattr(app_module, "_pending_application_services", [pending])

    app_module._shutdown_application_services()

    assert active.close_calls == pending.close_calls == 1
    assert app_module._active_application_service is active
    assert app_module._pending_application_services == [active]

    app_module._shutdown_application_services()
    assert active.close_calls == 2
    assert app_module._active_application_service is None
    assert app_module._pending_application_services == []


def test_concurrent_release_calls_do_not_close_service_concurrently():
    class FakeService:
        def __init__(self):
            self.active_closes = 0
            self.max_active_closes = 0
            self.guard = threading.Lock()

        def close(self):
            with self.guard:
                self.active_closes += 1
                self.max_active_closes = max(
                    self.max_active_closes, self.active_closes
                )
            time.sleep(0.03)
            with self.guard:
                self.active_closes -= 1

    service = FakeService()
    threads = [threading.Thread(
        target=app_module._close_cached_application_service, args=(service,)
    ) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert service.max_active_closes == 1


def test_qdrant_lock_conflict_has_actionable_message_without_storage_details():
    message = app_module._service_initialization_error_message(SimpleNamespace(
        degraded_reason=(
            "RuntimeError: Storage path C:/private is already accessed by "
            "another instance of Qdrant client"
        )
    ))
    assert "another application process" in message
    assert "Close the other Streamlit instance" in message
    assert "C:/private" not in message

    generic = app_module._service_initialization_error_message(
        SimpleNamespace(degraded_reason="unrelated initialization failure")
    )
    assert "Check local storage and the server configuration" in generic
    assert "unrelated initialization failure" not in generic


def test_evaluation_page_gets_shared_service_without_initializing_it(monkeypatch):
    class FakeService:
        def __init__(self):
            self.initialized = False
            self.degraded = False
            self.initialize_calls = 0

        def initialize(self):
            self.initialize_calls += 1
            self.initialized = True

    service = FakeService()
    monkeypatch.setattr(app_module, "_get_cached_application_service", lambda: service)

    actual_service, ready = app_module.get_application_service(initialize=False)

    assert actual_service is service
    assert ready is True
    assert service.initialize_calls == 0


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"status": "indexed"}, ("Successfully indexed", "success")),
        ({"status": "duplicate"}, ("Duplicate detected", "info")),
        ({"status": "unsupported"}, ("Unsupported file", "warning")),
        ({"status": "rejected"}, ("Upload rejected", "warning")),
        ({"status": "failed"}, ("Indexing failed", "error")),
    ],
)
def test_upload_result_labels(result, expected):
    assert classify_upload_result(result) == expected


def test_duplicate_and_failed_results_use_clear_status_messages(monkeypatch):
    from frontend.components import document_library

    messages = []
    monkeypatch.setattr(
        document_library.st,
        "info",
        lambda message: messages.append(("info", message)),
    )
    monkeypatch.setattr(
        document_library.st,
        "error",
        lambda message: messages.append(("error", message)),
    )

    document_library._show_result({"filename": "notes.txt", "status": "duplicate"})
    document_library._show_result({"filename": "broken.pdf", "status": "failed"})

    assert messages[0][0] == "info"
    assert "Duplicate detected" in messages[0][1]
    assert messages[1][0] == "error"
    assert "Indexing failed" in messages[1][1]


def test_upload_calls_application_service_and_persists_results(monkeypatch):
    from frontend.components import document_library

    calls = []
    service = SimpleNamespace(
        degraded=False,
        ingest_upload=lambda filename, content: calls.append((filename, content))
        or {"status": "duplicate", "filename": filename},
        ingest_upload_batch=lambda uploads: [
            calls.append((upload.name, upload.getvalue()))
            or {"status": "duplicate", "filename": upload.name}
            for upload in uploads
        ],
        get_document_inventory=lambda: [],
    )
    uploaded = SimpleNamespace(name="notes.txt", size=4, getvalue=lambda: b"text")
    uploader_options = {}
    monkeypatch.setattr(
        document_library.st,
        "file_uploader",
        lambda *a, **kwargs: uploader_options.update(kwargs) or [uploaded],
    )
    monkeypatch.setattr(document_library.st, "button", lambda *a, **k: True)
    monkeypatch.setattr(
        document_library.st, "spinner", lambda *a, **k: NullContext()
    )
    monkeypatch.setattr(document_library.st, "success", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "warning", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "error", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "title", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "markdown", lambda *a, **k: None)
    monkeypatch.setattr(document_library.st, "write", lambda *a, **k: None)

    session_state = {}
    monkeypatch.setattr(document_library.st, "session_state", session_state)
    document_library.render_document_library(service)

    assert calls == [("notes.txt", b"text")]
    assert uploader_options["max_upload_size"] == 25
    assert session_state["document_library_results"][0]["status"] == "duplicate"


def _patch_document_library_streamlit(monkeypatch, *, selected_files=None, upload_clicked=False):
    from frontend.components import document_library

    events = []
    for name in (
        "title", "caption", "markdown", "write", "info", "warning",
        "success", "error",
    ):
        monkeypatch.setattr(
            document_library.st,
            name,
            lambda *args, _name=name, **kwargs: events.append((_name, args)),
        )
    monkeypatch.setattr(
        document_library.st,
        "file_uploader",
        lambda *args, **kwargs: selected_files,
    )
    monkeypatch.setattr(
        document_library.st,
        "button",
        lambda label, **kwargs: upload_clicked and label == "Upload and index documents",
    )
    monkeypatch.setattr(document_library.st, "spinner", lambda *a, **k: NullContext())
    monkeypatch.setattr(
        document_library.st,
        "dataframe",
        lambda data, **kwargs: events.append(("dataframe", data)),
    )
    monkeypatch.setattr(document_library.st, "session_state", {})
    return events


def test_document_library_renders_previously_indexed_documents(monkeypatch):
    from frontend.components import document_library

    events = _patch_document_library_streamlit(monkeypatch)
    service = SimpleNamespace(
        degraded=False,
        get_document_inventory=lambda: [{
            "filename": "06_02_A_Kashikar.pdf",
            "chunk_count": 5,
            "file_type": "PDF",
            "indexing_status": "indexed",
        }],
    )

    document_library.render_document_library(service)

    assert ("dataframe", [{
        "Document": "06_02_A_Kashikar.pdf",
        "Indexed chunks": 5,
        "File type": "PDF",
        "Status": "Indexed",
    }]) in events


def test_document_library_shows_empty_inventory_and_fallback_filename(monkeypatch):
    from frontend.components import document_library

    empty_events = _patch_document_library_streamlit(monkeypatch)
    document_library.render_document_library(SimpleNamespace(
        degraded=False, get_document_inventory=lambda: []
    ))
    assert any(
        "No indexed documents yet" in str(event)
        for event in empty_events
    )

    fallback_events = _patch_document_library_streamlit(monkeypatch)
    document_library.render_document_library(SimpleNamespace(
        degraded=False,
        get_document_inventory=lambda: [{
            "filename": None, "chunk_count": 1, "file_type": None,
        }],
    ))
    assert ("dataframe", [{
        "Document": "Unnamed document 1",
        "Indexed chunks": 1,
        "File type": "Unavailable",
        "Status": "Indexed",
    }]) in fallback_events


def test_document_library_shows_inventory_after_successful_ingestion(monkeypatch):
    from frontend.components import document_library

    uploaded = SimpleNamespace(name="new.pdf", size=10, getvalue=lambda: b"pdf bytes")
    events = _patch_document_library_streamlit(
        monkeypatch, selected_files=[uploaded], upload_clicked=True
    )
    inventory = []

    def ingest_upload_batch(uploads):
        inventory[:] = [{
            "filename": uploads[0].name,
            "chunk_count": 5,
            "file_type": "PDF",
            "indexing_status": "indexed",
        }]
        return [{"filename": uploads[0].name, "status": "indexed", "chunks_indexed": 5}]

    service = SimpleNamespace(
        degraded=False,
        ingest_upload_batch=ingest_upload_batch,
        get_document_inventory=lambda: list(inventory),
    )

    document_library.render_document_library(service)

    assert ("dataframe", [{
        "Document": "new.pdf",
        "Indexed chunks": 5,
        "File type": "PDF",
        "Status": "Indexed",
    }]) in events


class NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
