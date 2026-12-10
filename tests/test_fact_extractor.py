"""Tests for incremental, idempotent, Pydantic-validated fact_extractor pipeline."""

import json
import logging

import fact_extractor
import memory_db as db


def test_quality_checks_reject_empty_too_long_bad_confidence_and_duplicates(caplog):
    """validate_candidates rejects empty, oversized, invalid-confidence, and duplicate facts."""
    caplog.set_level(logging.WARNING)
    existing = ["Prefers Python"]
    too_long = "x" * (fact_extractor.MAX_FACT_LENGTH + 1)
    candidates = [
        {"fact": "   ", "confidence": 0.9},
        {"fact": too_long, "confidence": 0.9},
        {"fact": "Valid length fact", "confidence": 1.5},
        {"fact": "  prefers   python ", "confidence": 0.8},
        {"fact": "Uses PostgreSQL", "confidence": 0.92, "source_message_id": 10},
        {"fact": "uses   postgresql", "confidence": 0.7, "source_message_id": 11},
    ]

    accepted, rejected = fact_extractor.validate_candidates(
        candidates, existing_facts=existing, valid_message_ids={10}
    )

    assert len(accepted) == 1
    assert accepted[0].fact == "Uses PostgreSQL"
    assert accepted[0].source_message_id == 10
    assert rejected == 5
    assert "Rejected" in caplog.text


def test_running_extraction_twice_is_idempotent(store, fake_embeddings, fake_llm):
    """Running extraction twice processes new messages once and writes nothing the second time."""
    m1 = db.save_message("alice", "user", "I am building an API in FastAPI")
    db.save_message("alice", "assistant", "Sounds great!")

    client = fake_llm(
        reply=json.dumps(
            {
                "facts": [
                    {
                        "fact": "Building an API in FastAPI",
                        "confidence": 0.9,
                        "source_message_id": m1,
                    }
                ]
            }
        )
    )

    first = fact_extractor.run_extraction_for_user("alice")
    assert first["status"] == "success"
    assert first["rows_read"] == 2
    assert first["facts_written"] == 1
    assert first["watermark"] == m1 + 1
    assert len(client.calls) == 1

    second = fact_extractor.run_extraction_for_user("alice")
    assert second["status"] == "noop"
    assert second["rows_read"] == 0
    assert second["facts_written"] == 0
    assert second["facts_rejected"] == 0
    # Second run must not even invoke the LLM since no messages are newer than watermark.
    assert len(client.calls) == 1
    assert db.get_all_facts("alice") == ["Building an API in FastAPI"]


def test_incremental_watermark_processes_only_newer_messages(store, fake_embeddings, fake_llm):
    """After advancing watermark, subsequent runs only read newly arrived messages."""
    m1 = db.save_message("alice", "user", "I use Windows")
    m2 = db.save_message("alice", "assistant", "Got it")
    fake_llm(reply=json.dumps({"facts": [{"fact": "Uses Windows", "source_message_id": m1}]}))
    first = fact_extractor.run_extraction_for_user("alice")
    assert first["watermark"] == m2

    m3 = db.save_message("alice", "user", "I also prefer dark mode")
    m4 = db.save_message("alice", "assistant", "Noted")
    client2 = fake_llm(
        reply=json.dumps({"facts": [{"fact": "Prefers dark mode", "source_message_id": m3}]})
    )
    second = fact_extractor.run_extraction_for_user("alice")

    assert second["rows_read"] == 2
    assert second["facts_written"] == 1
    assert second["watermark"] == m4
    sent_prompt = client2.calls[0]["messages"][0]["content"]
    assert "I use Windows" not in sent_prompt
    assert "I also prefer dark mode" in sent_prompt


def test_failed_extraction_records_pipeline_run_and_preserves_watermark(
    store, fake_embeddings, fake_llm
):
    """Invalid JSON or empty LLM replies log a failed pipeline_runs row without advancing watermark."""
    db.save_message("alice", "user", "I live in Delhi")
    db.save_message("alice", "assistant", "Nice!")
    fake_llm(reply="not valid json at all")

    result = fact_extractor.run_extraction_for_user("alice")

    assert result["status"] == "failed"
    assert result["facts_written"] == 0
    assert db.get_extraction_watermark("alice") == 0
    runs = db.get_pipeline_runs("alice")
    assert len(runs) == 1
    assert runs[0]["status"] == "failed"
    assert runs[0]["error"]


def test_extraction_reinforces_decays_and_tracks_goals(store, fake_embeddings, fake_llm):
    """Extractor applies reinforced_fact_ids, corrected_fact_ids, goals, and completed_goal_ids."""
    db.save_fact(
        "alice",
        "Lives in Delhi",
        confidence=0.3,
        embedding=fake_embeddings("Lives in Delhi"),
    )
    db.save_fact(
        "alice",
        "Codes in Python",
        confidence=0.8,
        embedding=fake_embeddings("Codes in Python"),
    )
    delhi_id = db.get_facts_with_ids("alice")[0][0]
    py_id = db.get_facts_with_ids("alice")[1][0]
    old_goal_id = db.save_goal("alice", "Set up PostgreSQL", priority="medium")

    m1 = db.save_message("alice", "user", "I moved to Pune, still love Python, and want to ship v2!")
    db.save_message("alice", "assistant", "Congrats on the move!")

    fake_llm(
        reply=json.dumps(
            {
                "facts": [{"fact": "Lives in Pune", "confidence": 0.95, "source_message_id": m1}],
                "reinforced_fact_ids": [py_id],
                "corrected_fact_ids": [delhi_id],
                "goals": [{"goal": "Ship v2 release", "priority": "high", "source_message_id": m1}],
                "completed_goal_ids": [old_goal_id],
            }
        )
    )

    result = fact_extractor.run_extraction_for_user("alice")

    assert result["status"] == "success"
    assert result["facts_written"] == 1
    assert result["facts_reinforced"] == 1
    assert result["facts_decayed"] == 1
    assert result["goals_written"] == 1
    assert result["goals_completed"] == 1

    active_facts = db.get_all_facts("alice")
    assert "Lives in Pune" in active_facts
    assert "Lives in Delhi" not in active_facts
    assert db.get_facts_detailed("alice")[0]["confidence"] > 0.85
    assert [g["goal"] for g in db.get_active_goals("alice")] == ["Ship v2 release"]
