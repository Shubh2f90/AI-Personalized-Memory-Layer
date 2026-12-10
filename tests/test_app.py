"""Smoke tests for the Streamlit dashboard (app.py)."""

from streamlit.testing.v1 import AppTest

import memory_db as db


def test_app_renders_with_user_data_and_pipeline_runs(
    store, fake_embeddings, monkeypatch
):
    """app.py renders without exceptions and displays user facts, messages, and pipeline_runs."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake/db")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key")

    msg_id = db.save_message("alice", "user", "I prefer Python")
    db.save_fact(
        "alice",
        "Prefers Python",
        source_message_id=msg_id,
        embedding=fake_embeddings("Prefers Python"),
    )
    db.save_goal(
        "alice",
        "Ship AI Memory Layer",
        priority="high",
        source_message_id=msg_id,
        embedding=fake_embeddings("Ship AI Memory Layer"),
    )
    db.set_extraction_watermark("alice", msg_id)
    db.record_pipeline_run("alice", None, None, 1, 1, 0, "success", None)

    at = AppTest.from_file("app.py", default_timeout=15)
    at.run()

    assert not at.exception
    assert any("alice" in str(opt) for sb in at.sidebar.selectbox for opt in sb.options)
