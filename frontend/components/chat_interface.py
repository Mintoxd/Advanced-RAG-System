"""Conversational question answering through the cached ApplicationService."""

import time
import uuid

import streamlit as st

from configs.reranking_config import RERANKING_CONFIG
from configs.retrieval_config import RETRIEVAL_CONFIG
from frontend.components.source_view import render_source_references


CHAT_DEFAULT_TOP_K = RETRIEVAL_CONFIG["hybrid"]["final_top_k"]
CHAT_MAX_TOP_K = max(
    CHAT_DEFAULT_TOP_K, RERANKING_CONFIG["candidate_top_k"]
)
CHAT_MIN_TOP_K = 1


def _capture_submission():
    question = st.session_state.get("chat_question_input")
    if isinstance(question, str):
        st.session_state["chat_pending_submission"] = {
            "request_id": uuid.uuid4().hex,
            "question": question,
        }


def _answer_message(service, question, limit, rerank):
    """Call ApplicationService once and return a renderable assistant message."""
    if not isinstance(question, str) or not question.strip():
        return {
            "role": "assistant",
            "content": "Please enter a question before submitting.",
        }

    started = time.perf_counter()
    try:
        result = service.answer(
            question=question,
            limit=limit,
            rerank=rerank,
        )
    except Exception:
        return {
            "role": "assistant",
            "content": (
                "I couldn't complete that request. Please try again later or "
                "check the application service status."
            ),
        }

    response = {
        "role": "assistant",
        "content": result.get("answer") or "No answer was returned.",
        "sources": result.get("sources") or [],
        "retrieved_sources": result.get("retrieved_sources") or [],
        "retrieved_chunks_details": result.get("retrieved_chunks_details") or [],
        "model": result.get("model"),
        "retrieved_chunks": result.get("retrieved_chunks"),
        "usage": result.get("usage") or {},
        "latency_seconds": time.perf_counter() - started,
    }
    return response


def _render_assistant_message(message):
    with st.chat_message("assistant"):
        st.markdown(message.get("content", ""))
        model = message.get("model")
        if model:
            st.caption(f"Model: {model}")
        retrieved_chunks = message.get("retrieved_chunks")
        if isinstance(retrieved_chunks, int):
            st.caption(f"Context chunks used: {retrieved_chunks}")
        latency = message.get("latency_seconds")
        if isinstance(latency, (int, float)):
            st.caption(f"Response time: {latency:.2f} seconds")
        render_source_references(message)


def _render_history(messages):
    for message in messages:
        role = message.get("role")
        if role not in {"user", "assistant"}:
            continue
        if role == "user":
            with st.chat_message("user"):
                st.markdown(message.get("content", ""))
        else:
            _render_assistant_message(message)


def _clear_conversation():
    st.session_state["chat_messages"] = []
    st.session_state.pop("chat_pending_submission", None)
    st.session_state.pop("chat_processing_request_id", None)


def _navigate_to_library():
    """Update navigation in a widget callback before the next app rerun."""
    st.session_state["application_navigation"] = "Document Library"


def _render_retrieval_settings():
    with st.sidebar.expander("Retrieval settings", expanded=False):
        limit = st.number_input(
            "Top-K results",
            min_value=CHAT_MIN_TOP_K,
            max_value=CHAT_MAX_TOP_K,
            value=CHAT_DEFAULT_TOP_K,
            step=1,
            key="chat_top_k",
            help="Number of candidate chunks passed through retrieval.",
        )
        rerank = st.checkbox(
            "Enable Cross-Encoder reranking",
            value=False,
            key="chat_rerank",
        )
    return int(limit), bool(rerank)


def render_chat_interface(service, service_ready=True):
    st.title("AI Chat")
    st.caption(
        "Ask questions about your indexed documents. Answers are grounded in "
        "retrieved context and verified source citations are shown separately."
    )
    if not service_ready or service.degraded:
        st.warning("Chat is unavailable while the document service is not ready.")
        return

    try:
        statistics = service.get_dashboard_statistics()
    except Exception:
        st.error("The document service is unavailable. Please restart the application.")
        return
    if statistics["chunk_count"] == 0:
        st.info("No documents are indexed yet. Add documents in the Document Library to start chatting.")
        st.button(
            "Open Document Library",
            key="chat_open_library",
            on_click=_navigate_to_library,
        )
        return

    limit, rerank = _render_retrieval_settings()
    if st.button("Clear conversation", key="chat_clear_conversation"):
        _clear_conversation()
        st.rerun()

    messages = st.session_state.setdefault("chat_messages", [])
    _render_history(messages)
    st.chat_input(
        "Ask a question about your documents...",
        key="chat_question_input",
        on_submit=_capture_submission,
    )

    pending = st.session_state.get("chat_pending_submission")
    if not pending:
        return
    request_id = pending.get("request_id")
    if not request_id or request_id == st.session_state.get("chat_processing_request_id"):
        return

    # Consume the submission before invoking the backend so a Streamlit rerun
    # cannot process the same event twice.
    st.session_state["chat_processing_request_id"] = request_id
    st.session_state.pop("chat_pending_submission", None)
    question = pending.get("question", "")
    messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question if question.strip() else "(Empty question)")

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents and preparing an answer..."):
            response = _answer_message(service, question, limit, rerank)
        messages.append(response)
        st.markdown(response.get("content", ""))
        if response.get("model"):
            st.caption(f"Model: {response['model']}")
        if isinstance(response.get("retrieved_chunks"), int):
            st.caption(f"Context chunks used: {response['retrieved_chunks']}")
        if isinstance(response.get("latency_seconds"), (int, float)):
            st.caption(f"Response time: {response['latency_seconds']:.2f} seconds")
        render_source_references(response)
