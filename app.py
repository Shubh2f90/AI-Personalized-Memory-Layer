"""
app.py
Streamlit dashboard for the AI Personalized Memory Layer.

Provides:
- User selector (switch between existing users or create a new user_id)
- Chat view with exact retrieved facts (and cosine similarities) injected into the prompt
- Pipeline view showing pipeline_runs (rows read/written/rejected), watermark, and both tables (messages & facts)

Strictly follows layer separation: app.py -> chat_engine.py -> memory_db.py.
"""

from __future__ import annotations

import os
from dotenv import load_dotenv
import streamlit as st

import chat_engine as engine

load_dotenv()


@st.cache_resource
def ensure_initialized() -> bool:
    """Initialize PostgreSQL tables and pgvector extension once per Streamlit server."""
    engine.initialize_storage()
    return True


def check_env_ready() -> list[str]:
    """Return a list of missing required environment variable names."""
    missing = []
    if not os.environ.get("DATABASE_URL"):
        missing.append("DATABASE_URL")
    if not os.environ.get("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    return missing


def render_sidebar() -> tuple[str, int, bool]:
    """Render user selector, retrieval settings, and manual pipeline controls."""
    st.sidebar.title("Memory Layer Controls")

    known_users = engine.list_known_users()
    default_options = known_users if known_users else ["alice"]
    selected_existing = st.sidebar.selectbox(
        "Existing users",
        options=["<custom>"] + default_options,
        index=1 if default_options else 0,
    )
    custom_user = st.sidebar.text_input(
        "Active user_id",
        value="alice" if selected_existing == "<custom>" else selected_existing,
        help="Switch user_id to verify strict per-user isolation.",
    )
    user_id = custom_user.strip() or "alice"

    st.sidebar.divider()
    top_k = st.sidebar.slider("Top-k facts injected", min_value=1, max_value=10, value=5)
    auto_extract = st.sidebar.checkbox("Auto-extract facts after each turn", value=True)

    st.sidebar.divider()
    if st.sidebar.button("Run Extraction Now", use_container_width=True):
        run = engine.extract_facts_from_conversation(user_id)
        st.sidebar.success(
            f"Run #{run['run_id']} ({run['status']}): "
            f"read={run['rows_read']}, written={run['facts_written']}, rejected={run['facts_rejected']}"
        )

    if st.sidebar.button("Clear User Memory", type="secondary", use_container_width=True):
        removed = engine.clear_user_memory(user_id)
        st.sidebar.info(f"Cleared {removed} facts for '{user_id}'.")
        st.rerun()

    return user_id, top_k, auto_extract


def render_chat_tab(user_id: str, top_k: int, auto_extract: bool) -> None:
    """Render conversation history, chat input, and exact facts injected into the prompt."""
    st.subheader(f"Chat as `{user_id}`")

    if "last_retrieved_by_user" not in st.session_state:
        st.session_state["last_retrieved_by_user"] = {}

    history = engine.get_user_messages(user_id, limit=50)
    if not history:
        st.info("No messages yet for this user. Send a message below to start.")
    for msg in history:
        with st.chat_message(str(msg["role"])):
            st.markdown(str(msg["content"]))

    last_retrieved = st.session_state["last_retrieved_by_user"].get(user_id)
    if last_retrieved is not None:
        with st.expander(
            f"Exact retrieved facts injected into the prompt ({len(last_retrieved)})",
            expanded=True,
        ):
            if not last_retrieved:
                st.caption("No stored facts matched above baseline for that turn.")
            else:
                for item in last_retrieved:
                    st.markdown(
                        f"- **[#{item['id']}]** {item['fact']} "
                        f"*(cosine similarity: `{item['similarity']:.3f}`)*"
                    )

    prompt = st.chat_input(f"Message assistant as {user_id}...")
    if prompt:
        result = engine.chat_turn(
            user_id=user_id,
            user_message=prompt,
            top_k=top_k,
            run_extraction=auto_extract,
        )
        st.session_state["last_retrieved_by_user"][user_id] = result["retrieved_facts"]
        st.rerun()


def render_pipeline_tab(user_id: str) -> None:
    """Render pipeline_runs metrics/table and both underlying tables (facts & messages)."""
    st.subheader("Data Pipeline & Memory Inspector")

    watermark = engine.get_user_watermark(user_id)
    runs = engine.get_pipeline_runs(limit=25)
    latest = runs[0] if runs else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("User Watermark (msg id)", watermark)
    c2.metric("Last Rows Read", latest["rows_read"] if latest else 0)
    c3.metric("Last Facts Written", latest["facts_written"] if latest else 0)
    c4.metric("Last Facts Rejected", latest["facts_rejected"] if latest else 0)

    st.markdown("#### `pipeline_runs` (latest 25)")
    if runs:
        st.dataframe(runs, use_container_width=True, hide_index=True)
    else:
        st.caption("No extraction pipeline runs recorded yet.")

    st.divider()
    col_facts, col_msgs = st.columns(2)

    with col_facts:
        st.markdown(f"#### `facts` table (`{user_id}`)")
        facts_rows = engine.get_user_memory(user_id)
        if facts_rows:
            st.dataframe(facts_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No facts stored for this user yet.")

    with col_msgs:
        st.markdown(f"#### `messages` table (`{user_id}`)")
        msg_rows = engine.get_user_messages(user_id, limit=50)
        if msg_rows:
            st.dataframe(msg_rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No messages stored for this user yet.")


def main() -> None:
    """Configure Streamlit page and render the memory layer dashboard."""
    st.set_page_config(
        page_title="AI Personalized Memory Layer",
        page_icon="🧠",
        layout="wide",
    )
    st.title("AI Personalized Memory Layer")
    st.caption(
        "Per-user semantic memory with pgvector retrieval and incremental Pydantic-checked extraction."
    )

    missing = check_env_ready()
    if missing:
        st.error(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Configure them in `.env` or your host settings."
        )
        st.stop()

    ensure_initialized()
    user_id, top_k, auto_extract = render_sidebar()

    chat_tab, pipeline_tab = st.tabs(["Chat & Injected Facts", "Pipeline & Tables"])
    with chat_tab:
        render_chat_tab(user_id, top_k, auto_extract)
    with pipeline_tab:
        render_pipeline_tab(user_id)


if __name__ == "__main__":
    main()
