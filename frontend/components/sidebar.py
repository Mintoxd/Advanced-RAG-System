"""Sidebar navigation shared by the application pages."""

import streamlit as st


NAVIGATION_ITEMS = ("Dashboard", "Document Library", "AI Chat", "Evaluation")


def render_navigation():
    st.sidebar.markdown("### Workspace")
    return st.sidebar.radio(
        "Navigate",
        NAVIGATION_ITEMS,
        key="application_navigation",
        label_visibility="collapsed",
    )
