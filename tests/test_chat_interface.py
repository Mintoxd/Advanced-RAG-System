from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from frontend.components import chat_interface, source_view


class FakeExpander:
    def __init__(self, label, records):
        self.label = label
        self.records = records

    def __enter__(self):
        self.records.append(("expander", self.label))
        return self

    def __exit__(self, *args):
        return False


def patch_chat_ui(monkeypatch, session_state, *, submitted_question=None,
                  clear_clicked=False, captured=None):
    captured = captured if captured is not None else []
    st = chat_interface.st
    monkeypatch.setattr(st, "session_state", session_state)
    for name in ("title", "caption", "info", "warning", "error", "markdown", "write"):
        monkeypatch.setattr(
            st, name, lambda *args, _name=name, **kwargs: captured.append((_name, args))
        )
    monkeypatch.setattr(st, "button", lambda label, **kwargs: clear_clicked)
    monkeypatch.setattr(st, "chat_message", lambda role: _recording_context(role, captured))
    monkeypatch.setattr(st, "spinner", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(
        st,
        "chat_input",
        lambda *args, **kwargs: _submit_question(
            kwargs.get("on_submit"), session_state, submitted_question
        ),
    )
    monkeypatch.setattr(st, "rerun", lambda: captured.append(("rerun", ())))
    monkeypatch.setattr(
        st.sidebar,
        "expander",
        lambda label, **kwargs: FakeExpander(label, captured),
    )
    monkeypatch.setattr(
        st,
        "number_input",
        lambda *args, **kwargs: session_state.setdefault(
            kwargs["key"], kwargs["value"]
        ),
    )
    monkeypatch.setattr(
        st,
        "checkbox",
        lambda *args, **kwargs: session_state.setdefault(
            kwargs["key"], kwargs["value"]
        ),
    )
    monkeypatch.setattr(
        st,
        "expander",
        lambda label, **kwargs: FakeExpander(label, captured),
    )
    return captured


def _submit_question(callback, state, question):
    if question is not None:
        state["chat_question_input"] = question
        callback()
    return None


class _recording_context:
    def __init__(self, role, captured):
        self.role = role
        self.captured = captured

    def __enter__(self):
        self.captured.append(("chat_message", self.role))
        return self

    def __exit__(self, *args):
        return False


def test_chat_submission_forwards_limit_and_rerank_and_persists_history(monkeypatch):
    state = {}
    events = patch_chat_ui(monkeypatch, state, submitted_question="What is RAG?")
    calls = []
    service = SimpleNamespace(
        degraded=False,
        get_dashboard_statistics=lambda: {"chunk_count": 3},
        answer=lambda **kwargs: calls.append(kwargs) or {
            "answer": "RAG combines retrieval and generation.",
            "sources": [],
            "retrieved_sources": [],
            "retrieved_chunks_details": [],
            "retrieved_chunks": 1,
            "model": "gemini-test",
            "usage": {},
        },
    )
    state["chat_top_k"] = 7
    state["chat_rerank"] = True

    chat_interface.render_chat_interface(service)

    assert calls == [{"question": "What is RAG?", "limit": 7, "rerank": True}]
    assert [message["role"] for message in state["chat_messages"]] == [
        "user", "assistant"
    ]
    assert state["chat_messages"][0]["content"] == "What is RAG?"
    assert state["chat_messages"][1]["model"] == "gemini-test"
    assert "Response time:" in str(events)
    assert "chat_pending_submission" not in state

    # A normal rerun has no new chat_input submit event and cannot replay the request.
    patch_chat_ui(monkeypatch, state, submitted_question=None, captured=events)
    chat_interface.render_chat_interface(service)
    assert len(calls) == 1


def test_empty_collection_guides_user_without_calling_answer(monkeypatch):
    events = patch_chat_ui(monkeypatch, {})
    calls = []
    service = SimpleNamespace(
        degraded=False,
        get_dashboard_statistics=lambda: {"chunk_count": 0},
        answer=lambda **kwargs: calls.append(kwargs),
    )

    chat_interface.render_chat_interface(service)

    assert calls == []
    assert any(
        "Document Library" in str(args)
        for name, args in events if name == "info"
    )


def test_empty_question_does_not_call_service():
    calls = []
    service = SimpleNamespace(answer=lambda **kwargs: calls.append(kwargs))

    message = chat_interface._answer_message(service, "  ", 5, False)

    assert calls == []
    assert "enter a question" in message["content"].lower()


def test_backend_exception_is_replaced_with_safe_message():
    def fail(**kwargs):
        raise RuntimeError("secret API key and traceback")

    message = chat_interface._answer_message(
        SimpleNamespace(answer=fail), "question", 5, False
    )

    assert "couldn't complete" in message["content"]
    assert "secret" not in message["content"]


def test_clear_conversation_removes_messages_and_pending_request(monkeypatch):
    state = {
        "chat_messages": [{"role": "user", "content": "old"}],
        "chat_pending_submission": {"request_id": "one"},
        "chat_processing_request_id": "one",
    }
    monkeypatch.setattr(chat_interface.st, "session_state", state)

    chat_interface._clear_conversation()

    assert state["chat_messages"] == []
    assert "chat_pending_submission" not in state
    assert "chat_processing_request_id" not in state


def test_history_renders_existing_user_and_assistant_messages(monkeypatch):
    events = []
    st = chat_interface.st
    monkeypatch.setattr(st, "chat_message", lambda role: _recording_context(role, events))
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))
    monkeypatch.setattr(st, "write", lambda text: events.append(("write", text)))

    chat_interface._render_history([
        {"role": "user", "content": "Prior question"},
        {"role": "assistant", "content": "Prior answer", "sources": []},
    ])

    assert ("markdown", "Prior question") in events
    assert ("markdown", "Prior answer") in events
    assert ("chat_message", "user") in events
    assert ("chat_message", "assistant") in events


def test_verified_and_uncited_sources_are_rendered_separately(monkeypatch):
    events = []
    st = source_view.st
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "write", lambda text: events.append(("write", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))
    message = {
        "sources": [{"filename": "cited.pdf", "page_number": 2}],
        "retrieved_sources": [
            {"filename": "cited.pdf", "page_number": 2},
            {"filename": "retrieved-only.pdf", "page_number": 1},
        ],
        "retrieved_chunks_details": [{
            "content": "A useful preview of retrieved text.",
            "metadata": {"filename": "retrieved-only.pdf", "page_number": 1},
            "score": 0.42,
        }],
    }

    source_view.render_source_references(message)

    assert ("expander", "Verified citations (1)") in events
    assert ("expander", "Retrieved context not cited (1)") in events
    assert any("cited.pdf" in str(event) for event in events)
    assert any("retrieved-only.pdf" in str(event) for event in events)
    assert any(
        "Backend score (retriever-dependent): 0.4200" in str(event)
        for event in events
    )
    assert any("useful preview" in str(event) for event in events)


def test_missing_source_metadata_is_displayed_without_fabricated_filename(monkeypatch):
    events = []
    st = source_view.st
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "write", lambda text: events.append(("write", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))

    source_view.render_source_references({
        "sources": [{"page_number": None}],
        "retrieved_sources": [],
        "retrieved_chunks_details": [{"content": "preview", "metadata": {}}],
    })

    assert any("Filename unavailable" in str(event) for event in events)


def test_no_verified_citations_is_explicit(monkeypatch):
    events = []
    st = source_view.st
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))

    source_view.render_source_references({"sources": [], "retrieved_sources": []})

    assert any("No verified source citations" in str(event) for event in events)


def test_source_view_distinguishes_same_name_documents(monkeypatch):
    events = []
    st = source_view.st
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))
    sources = [
        {"filename": "same.pdf", "page_number": 1, "document_identity_type": "document_id",
         "document_identity": "document-one", "identity_status": "verified"},
        {"filename": "same.pdf", "page_number": 1, "document_identity_type": "document_id",
         "document_identity": "document-two", "identity_status": "verified"},
    ]

    source_view.render_source_references({"sources": sources, "retrieved_sources": sources})

    rendered = str(events)
    assert "Document documen" in rendered
    assert "Page 1" in rendered


def test_ambiguous_legacy_sources_are_not_marked_as_the_same(monkeypatch):
    events = []
    st = source_view.st
    monkeypatch.setattr(st, "markdown", lambda text: events.append(("markdown", text)))
    monkeypatch.setattr(st, "caption", lambda text: events.append(("caption", text)))
    monkeypatch.setattr(st, "expander", lambda label, **kwargs: FakeExpander(label, events))
    sources = [
        {"filename": "same.pdf", "page_number": 1, "citation_label": "[S1]", "identity_status": "unavailable"},
        {"filename": "same.pdf", "page_number": 1, "citation_label": "[S2]", "identity_status": "unavailable"},
    ]

    source_view.render_source_references({"sources": [sources[0]], "retrieved_sources": sources})

    assert any("identity unavailable" in str(event).lower() for event in events)
    assert ("expander", "Retrieved context not cited (2)") in events
