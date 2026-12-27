"""Streamlit UI for the local AI doubt solver.

UI only: PDF reading and page selection live in notes.py; every AI call,
cost calculation and log write lives in llm.py.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

import llm
import notes
from notes import Note, NoteError

ROOT = Path(__file__).resolve().parent
NOTES_DIR = ROOT / "notes"


@st.cache_data(show_spinner=False)
def _load_note_from_path(path_str: str, mtime: float) -> Note:
    # mtime is part of the cache key so edited files are re-read.
    return notes.load_note_from_path(path_str)


@st.cache_data(show_spinner=False)
def _load_note_from_bytes(pdf_bytes: bytes, name: str) -> Note:
    return notes.load_note_from_bytes(pdf_bytes, name)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "note_key": None,
        "note": None,
        "note_error": None,
        "messages": [],
        "chat_cost": 0.0,
        "chat_calls": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_chat() -> None:
    st.session_state.messages = []
    st.session_state.chat_cost = 0.0
    st.session_state.chat_calls = 0


def _discover_notes() -> dict[str, list[Path]]:
    courses: dict[str, list[Path]] = {}
    if not NOTES_DIR.is_dir():
        return courses
    for folder in sorted(NOTES_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        pdfs = sorted(folder.glob("*.pdf"), key=lambda p: p.name.lower())
        if pdfs:
            courses[folder.name] = pdfs
    return courses


def _sync_selected_note(
    uploaded: Any, chosen_path: Path | None
) -> None:
    """Switch the active note if the selection changed; changing resets the chat."""
    selection: tuple[str, str, bytes | None, Path | None, float] | None = None
    if uploaded is not None:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()[:12]
        selection = (f"upload:{uploaded.name}:{digest}", uploaded.name, data, None, 0.0)
    elif chosen_path is not None:
        try:
            mtime = chosen_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        rel = chosen_path.relative_to(ROOT).as_posix()
        selection = (f"file:{rel}:{mtime}", chosen_path.name, None, chosen_path, mtime)

    if selection is None:
        if st.session_state.note_key is not None:
            _reset_chat()
            st.session_state.note_key = None
            st.session_state.note = None
            st.session_state.note_error = None
        return

    key, name, data, path, mtime = selection
    if key == st.session_state.note_key:
        return

    # A different note starts a new chat.
    _reset_chat()
    st.session_state.note_key = key
    st.session_state.note = None
    st.session_state.note_error = None
    try:
        if data is not None:
            note = _load_note_from_bytes(data, name)
        else:
            assert path is not None
            note = _load_note_from_path(str(path), mtime)
        st.session_state.note = note
    except NoteError as exc:
        st.session_state.note_error = str(exc)


def _warnings_markdown(warnings: tuple[str, ...]) -> str:
    shown = warnings[:10]
    lines = [f"- {warning}" for warning in shown]
    if len(warnings) > len(shown):
        lines.append(f"- …and {len(warnings) - len(shown)} more page(s) left out.")
    return "\n".join(lines)


def _render_sidebar_note_controls() -> None:
    with st.sidebar:
        st.header("📚 Study note")
        courses = _discover_notes()

        chosen_path: Path | None = None
        if courses:
            course = st.selectbox("Course", list(courses), key="ui_course")
            paths = courses[course]
            by_name = {path.name: path for path in paths}
            chosen_name = st.selectbox(
                "Note",
                list(by_name),
                index=None,
                placeholder="Choose a note…",
                key=f"ui_note_{course}",
            )
            if chosen_name is not None:
                chosen_path = by_name[chosen_name]
        else:
            st.caption("No PDFs in notes/<course>/ yet. Add some or upload a PDF below.")

        uploaded = st.file_uploader("Or upload a PDF", type=["pdf"], key="ui_upload")
        if uploaded is not None:
            st.caption("The uploaded PDF is used while it is attached.")

        _sync_selected_note(uploaded, chosen_path)

        note: Note | None = st.session_state.note
        note_error: str | None = st.session_state.note_error
        if note_error:
            st.error(f"Could not use this PDF: {note_error}")
        if note is not None:
            if note.warnings:
                st.warning(_warnings_markdown(note.warnings))
            mode = "long note: most relevant pages sent" if notes.is_long_note(note) else "short note: sent whole"
            st.caption(
                f"{len(note.pages)} of {note.page_count} pages readable · "
                f"~{note.total_tokens:,} tokens · {mode}"
            )
            if not note.pages:
                st.error("No readable text was found in this note. Try another PDF.")


def _render_feedback(message: dict[str, Any], settings: llm.Settings) -> None:
    if message.get("error"):
        return
    feedback = message.get("feedback")
    message_id = str(message["message_id"])
    note_name = str(message.get("note_name", ""))
    if feedback is None:
        col_helpful, col_not_helpful = st.columns(2)
        if col_helpful.button("👍 Helpful", key=f"fb_helpful_{message_id}"):
            llm.log_feedback(
                settings, message_id=message_id, note_name=note_name, rating="helpful"
            )
            message["feedback"] = "helpful"
            st.rerun()
        if col_not_helpful.button("👎 Not helpful", key=f"fb_not_helpful_{message_id}"):
            llm.log_feedback(
                settings, message_id=message_id, note_name=note_name, rating="not_helpful"
            )
            message["feedback"] = "not_helpful"
            st.rerun()
    elif feedback == "helpful":
        st.caption("👍 Marked as helpful")
    else:
        st.caption("👎 Marked as not helpful")


def _render_message(message: dict[str, Any], settings: llm.Settings | None) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
        if message["role"] == "assistant" and settings is not None:
            _render_feedback(message, settings)


def _generate_answer(
    note: Note,
    question: str,
    history: list[dict[str, str]],
    settings: llm.Settings,
) -> dict[str, Any]:
    """Run query rewrite (if needed), page selection and the answer call."""
    message_id = llm.new_message_id()
    query = question
    total_cost = 0.0
    calls = 0

    if notes.should_rewrite_query(question, is_follow_up=bool(history), note=note):
        try:
            query_result = llm.make_search_query(
                settings,
                question=question,
                history=history,
                note_name=note.name,
                message_id=message_id,
                note_script=note.dominant_script,
            )
            query = query_result.query
            total_cost += query_result.usage.total_cost
            calls += 1
        except llm.LlmError:
            # The failed rewrite is already logged; search with the raw question.
            query = question

    pages = notes.select_pages(note, query)
    error = False
    try:
        answer = llm.answer_question(
            settings,
            question=question,
            pages=pages,
            history=history,
            note_name=note.name,
            message_id=message_id,
        )
        content = answer.text
        total_cost += answer.usage.total_cost
        calls += 1
    except llm.LlmError as exc:
        content = str(exc)
        error = True

    message = {
        "role": "assistant",
        "content": content,
        "message_id": message_id,
        "note_name": note.name,
        "feedback": None,
        "error": error,
    }
    return {"message": message, "cost": total_cost, "calls": calls}


def _format_cost(cost: float) -> str:
    return f"${cost:.6f}" if cost < 0.01 else f"${cost:.4f}"


def _render_cost_sidebar() -> None:
    with st.sidebar:
        st.divider()
        st.subheader("💰 AI cost (this chat)")
        st.markdown(f"### {_format_cost(float(st.session_state.chat_cost))}")
        calls = int(st.session_state.chat_calls)
        st.caption(f"{calls} model call{'s' if calls != 1 else ''} · prices from .env")


def main() -> None:
    st.set_page_config(page_title="Doubt Solver", page_icon="🎓", layout="centered")
    _init_state()

    try:
        settings: llm.Settings | None = llm.load_settings()
        settings_error: str | None = None
    except llm.ConfigError as exc:
        settings = None
        settings_error = str(exc)

    _render_sidebar_note_controls()
    note: Note | None = st.session_state.note
    note_error: str | None = st.session_state.note_error

    st.title("🎓 Doubt Solver")
    st.caption("Ask doubts from your selected study note. Answers cite page numbers.")

    if settings_error:
        st.error(f"Configuration problem: {settings_error}")
        st.info(
            "Create a `.env` file (copy `.env.example`), fill in `LLM_MODEL`, the "
            "provider API key variable, `INPUT_PRICE` and `OUTPUT_PRICE`, then "
            "restart the app."
        )

    if note_error:
        st.error(f"Could not use this PDF: {note_error}")
    elif note is None:
        st.info("Choose a study note from the sidebar (or upload a PDF) to begin.")
    elif not note.pages:
        st.error("This note has no readable pages. Try another PDF.")

    for message in st.session_state.messages:
        _render_message(message, settings)

    chat_ready = settings is not None and note is not None and bool(note.pages)
    question = st.chat_input(
        "Ask in Nepali, English or romanized Nepali…",
        disabled=not chat_ready,
    )

    if question and chat_ready:
        assert settings is not None and note is not None
        question = question.strip()
        if question:
            history = [
                {"role": message["role"], "content": str(message["content"])}
                for message in st.session_state.messages
                if not message.get("error")
            ]
            user_message = {"role": "user", "content": question}
            st.session_state.messages.append(user_message)
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    result = _generate_answer(note, question, history, settings)
                message = result["message"]
                if message["error"]:
                    st.error(message["content"])
                else:
                    st.markdown(message["content"])
                st.session_state.messages.append(message)
                st.session_state.chat_cost = float(st.session_state.chat_cost) + result["cost"]
                st.session_state.chat_calls = int(st.session_state.chat_calls) + result["calls"]
                if not message["error"]:
                    _render_feedback(message, settings)

    _render_cost_sidebar()


if __name__ == "__main__":
    main()
