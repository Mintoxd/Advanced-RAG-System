"""Render verified citations separately from retrieved context and chunks."""

import streamlit as st


def _filename(source):
    filename = source.get("filename")
    if not isinstance(filename, str) or not filename.strip() or filename == "Unknown document":
        return "Filename unavailable"
    return filename


def _source_key(source, allow_legacy=False):
    filename = _filename(source)
    if filename == "Filename unavailable":
        return None
    identity_type = source.get("document_identity_type")
    identity = source.get("document_identity")
    if identity_type and isinstance(identity, str) and identity:
        return identity_type, identity, source.get("page_number")
    # Filename/page is safe only when the answer contains one source with
    # that filename; colliding legacy records must remain distinct.
    if allow_legacy:
        return "legacy_filename", filename, source.get("page_number")
    return None


def _display_source(source, filename_collision=False, short_identity=None):
    filename = _filename(source)
    page = source.get("page_number")
    identity = source.get("document_identity")
    identity_type = source.get("document_identity_type")
    identity_status = source.get("identity_status")
    suffix = ""
    if filename_collision and isinstance(identity, str) and identity:
        suffix = f" · Document {short_identity or identity[:8]}"
    if page is not None:
        st.markdown(f"**{filename}** · Page {page}{suffix}")
    else:
        st.markdown(f"**{filename}{suffix}**")
    if identity_status == "unavailable":
        st.caption("Document identity unavailable; this legacy source may be ambiguous.")
    elif identity_type == "file_hash":
        st.caption("Legacy document identified by file hash.")
    file_type = source.get("file_type")
    if file_type:
        st.caption(f"File type: {file_type}")


def _chunk_label(chunk, index):
    metadata = chunk.get("metadata") or {}
    filename = metadata.get("filename") or metadata.get("source_filename")
    page = metadata.get("page_number")
    if not filename:
        filename = "Filename unavailable"
    label = f"{filename}"
    if page is not None:
        label += f" · Page {page}"
    return label


def render_source_references(message):
    """Render the backend's verified citations and retrieved chunk details."""
    verified_sources = message.get("sources") or []
    retrieved_sources = message.get("retrieved_sources") or []
    chunks = message.get("retrieved_chunks_details") or []
    filename_identities = {}
    for source in [*verified_sources, *retrieved_sources]:
        name = _filename(source)
        identity = source.get("document_identity")
        identity_type = source.get("document_identity_type")
        if identity_type and identity:
            key = (identity_type, identity)
        else:
            key = ("unknown", source.get("citation_label"), source.get("page_number"))
        filename_identities.setdefault(name, set()).add(key)

    identity_labels = {}
    for name, keys in filename_identities.items():
        persisted = [
            key for key in keys
            if key[0] != "unknown" and isinstance(key[1], str)
        ]
        for key in persisted:
            identity = key[1]
            length = min(8, len(identity))
            while any(
                other != key and other[1][:length] == identity[:length]
                for other in persisted
            ) and length < len(identity):
                length += 1
            identity_labels[(name, key)] = identity[:length]

    def source_key_for(source):
        filename = _filename(source)
        return _source_key(source, allow_legacy=len(filename_identities.get(filename, ())) == 1)

    def display(source):
        filename = _filename(source)
        identity_type = source.get("document_identity_type")
        identity = source.get("document_identity")
        key = (identity_type, identity) if identity_type and identity else None
        _display_source(
            source,
            len(filename_identities.get(filename, ())) > 1,
            identity_labels.get((filename, key)),
        )
    verified_keys = {
        source_key for source in verified_sources
        if (source_key := source_key_for(source)) is not None
    }

    st.markdown("#### Sources")
    if verified_sources:
        with st.expander(f"Verified citations ({len(verified_sources)})"):
            for source in verified_sources:
                display(source)
    else:
        st.caption("No verified source citations were returned for this answer.")

    uncited_sources = [
        source for source in retrieved_sources
        if source_key_for(source) not in verified_keys
    ]
    if uncited_sources:
        with st.expander(f"Retrieved context not cited ({len(uncited_sources)})"):
            for source in uncited_sources:
                display(source)

    if chunks:
        with st.expander(f"Retrieved chunks ({len(chunks)})"):
            for index, chunk in enumerate(chunks, start=1):
                st.markdown(f"**{_chunk_label(chunk, index)}**")
                score = chunk.get("score")
                if isinstance(score, (int, float)):
                    st.caption(f"Backend score (retriever-dependent): {score:.4f}")
                rerank_score = chunk.get("rerank_score")
                if isinstance(rerank_score, (int, float)):
                    st.caption(f"Rerank score: {rerank_score:.4f}")
                content = chunk.get("content")
                if isinstance(content, str) and content.strip():
                    preview = content.strip()
                    if len(preview) > 700:
                        preview = preview[:700].rstrip() + "..."
                    st.write(preview)
