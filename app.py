"""Streamlit UI for the Explainable Grammar and Writing Coach."""

from __future__ import annotations

import html

import streamlit as st

from explainer import explain_edit
from pipeline import DiffSegment, EditRecord, PipelineResources, analyze_text, load_resources

SAMPLE_TEXTS: dict[str, str] = {
    "Select an example...": "",
    "Everyday writing mistakes": (
        "Yesterday I go to the store for buy some milk, but they doesn't have none left. "
        "My friend have told me that the shop near park are much better."
    ),
    "Academic / formal email": (
        "I am writing to discuss about the project deadline which was move to next Friday. "
        "Each of the team members have complete their part, however we still need a feedback."
    ),
    "Spelling & punctuation": (
        "She recieve an award for her excellant work on Tuesday morning "
        "Its a great achievement that everyone are proud of."
    ),
}

CUSTOM_CSS = """
<style>
.coach-box {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    background-color: rgba(128, 128, 128, 0.05);
    line-height: 1.8;
    font-size: 1.03rem;
}
.diff-del {
    background-color: rgba(239, 68, 68, 0.22);
    color: #ef4444;
    text-decoration: line-through;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 600;
}
.diff-ins {
    background-color: rgba(34, 197, 94, 0.22);
    color: #22c55e;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 600;
}
.diff-tag {
    font-size: 0.75rem;
    font-family: monospace;
    background-color: #1d4ed8;
    color: #f8fafc;
    border: 1px solid #60a5fa;
    padding: 2px 6px;
    border-radius: 4px;
    margin-left: 4px;
    vertical-align: middle;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.edit-card {
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-left: 4px solid #3b82f6;
    border-radius: 10px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.9rem;
    background-color: rgba(128, 128, 128, 0.05);
}
.edit-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.edit-title {
    font-weight: 700;
    font-size: 1.02rem;
}
.errant-badge {
    font-family: monospace;
    font-size: 0.8rem;
    padding: 2px 9px;
    border-radius: 999px;
    background-color: #1d4ed8;
    color: #f8fafc;
    border: 1px solid #60a5fa;
    font-weight: 600;
}
.change-pill {
    display: inline-block;
    margin-bottom: 0.6rem;
    font-size: 0.95rem;
}
.meta-row {
    margin: 0.35rem 0;
    font-size: 0.95rem;
    line-height: 1.5;
}
</style>
"""


@st.cache_resource(show_spinner="Loading T5 grammar model, spaCy, and ERRANT...")
def get_pipeline() -> PipelineResources:
    """Load and cache NLP models across Streamlit reruns."""
    return load_resources()


def render_diff_html(diff_lines: list[list[DiffSegment]]) -> str:
    """Render ERRANT diff segments as styled HTML."""
    rendered_lines: list[str] = []

    for line_segments in diff_lines:
        if not line_segments:
            rendered_lines.append("<br>")
            continue

        parts: list[str] = []
        for seg in line_segments:
            ws = html.escape(seg.ws_after)
            tag_badge = f'<span class="diff-tag">{html.escape(seg.tag)}</span>' if seg.tag else ""

            if seg.kind == "equal":
                parts.append(f"{html.escape(seg.original)}{ws}")
            elif seg.kind == "insert":
                ins = html.escape(seg.corrected)
                parts.append(f'<span class="diff-ins">+ {ins}</span>{tag_badge}{ws}')
            elif seg.kind == "delete":
                dele = html.escape(seg.original)
                parts.append(f'<span class="diff-del">{dele}</span>{tag_badge}{ws}')
            elif seg.kind == "replace":
                dele = html.escape(seg.original)
                ins = html.escape(seg.corrected)
                parts.append(
                    f'<span class="diff-del">{dele}</span> '
                    f'<span class="diff-ins">{ins}</span>{tag_badge}{ws}'
                )

        rendered_lines.append(f"<p style='margin: 0 0 0.5rem 0;'>{''.join(parts)}</p>")

    return f'<div class="coach-box">{"".join(rendered_lines)}</div>'


def render_edit_card(index: int, edit: EditRecord) -> None:
    """Render a single explanation card for an ERRANT edit."""
    info = explain_edit(edit.tag, edit.original, edit.corrected)
    orig_esc = html.escape(edit.original)
    cor_esc = html.escape(edit.corrected)

    if edit.operation == "M" or (not edit.original and edit.corrected):
        change_html = f'<span class="diff-ins">+ {cor_esc}</span>'
    elif edit.operation == "U" or (edit.original and not edit.corrected):
        change_html = f'<span class="diff-del">{orig_esc}</span> &rarr; <em>(removed)</em>'
    else:
        change_html = (
            f'<span class="diff-del">{orig_esc}</span> &rarr; '
            f'<span class="diff-ins">{cor_esc}</span>'
        )

    card_html = f"""
    <div class="edit-card">
        <div class="edit-card-header">
            <span class="edit-title">{index}. {html.escape(str(info["title"]))}</span>
            <span class="errant-badge">{html.escape(edit.tag)}</span>
        </div>
        <div class="change-pill">{change_html}</div>
        <div class="meta-row"><strong>Why it changed:</strong> {html.escape(str(info["explanation"]))}</div>
        <div class="meta-row"><strong>Grammar rule:</strong> {html.escape(str(info["rule"]))}</div>
        <div class="meta-row"><strong>Writing tip:</strong> {html.escape(str(info["tip"]))}</div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Explainable Grammar & Writing Coach",
        page_icon="✍️",
        layout="centered",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title("✍️ Explainable Grammar & Writing Coach")
    st.caption(
        "Powered by `vennify/t5-base-grammar-correction`, `spaCy`, and `ERRANT` — "
        "see not just *what* changed, but *why*."
    )

    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    def _apply_sample() -> None:
        selected = st.session_state.get("sample_selector", "")
        if selected and SAMPLE_TEXTS.get(selected):
            st.session_state["input_text"] = SAMPLE_TEXTS[selected]

    st.selectbox(
        "Try a sample paragraph (optional)",
        options=list(SAMPLE_TEXTS.keys()),
        key="sample_selector",
        on_change=_apply_sample,
    )

    user_text = st.text_area(
        "Your writing",
        key="input_text",
        height=170,
        placeholder="Type or paste a paragraph here, then click Check & Explain...",
    )

    check_clicked = st.button("Check & Explain", type="primary", use_container_width=True)

    if check_clicked:
        if not user_text.strip():
            st.warning("Please enter a sentence or paragraph to check.")
            return

        resources = get_pipeline()
        with st.spinner("Analyzing grammar and extracting explanations..."):
            result = analyze_text(user_text, resources)

        edits: list[EditRecord] = result["edits"]

        st.divider()
        st.subheader("Corrected Text")
        st.markdown(
            f'<div class="coach-box">{html.escape(result["corrected_text"]).replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Copy plain corrected text"):
            st.code(result["corrected_text"], language=None)

        st.subheader("Color-Coded Diff")
        if not edits:
            st.success("No grammar or mechanics issues detected! Your text looks clean.")
            return

        st.markdown(render_diff_html(result["diff_lines"]), unsafe_allow_html=True)

        st.subheader(f"Explanation Cards ({len(edits)} {'edit' if len(edits) == 1 else 'edits'})")
        for idx, edit in enumerate(edits, start=1):
            render_edit_card(idx, edit)


if __name__ == "__main__":
    main()
