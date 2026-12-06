"""Tests for backfill_embeddings idempotency and per-user scoping."""

import backfill_embeddings
import memory_db as db


def test_backfill_embeds_missing_facts_and_is_idempotent(store, fake_embeddings):
    """Running backfill twice embeds missing rows once and does nothing the second time."""
    db.save_fact("alice", "prefers python")
    db.save_fact("bob", "prefers sql")
    db.save_fact("alice", "already embedded", embedding=fake_embeddings("already embedded"))

    first = backfill_embeddings.backfill_missing_embeddings()
    assert first == {"scanned": 2, "updated": 2}
    assert db.get_facts_missing_embeddings() == []

    second = backfill_embeddings.backfill_missing_embeddings()
    assert second == {"scanned": 0, "updated": 0}


def test_backfill_can_scope_to_single_user(store, fake_embeddings):
    """Passing user_id to backfill updates only that user's facts."""
    db.save_fact("alice", "likes tea")
    db.save_fact("bob", "likes coffee")

    stats = backfill_embeddings.backfill_missing_embeddings(user_id="alice")
    assert stats == {"scanned": 1, "updated": 1}
    assert [r["user_id"] for r in db.get_facts_missing_embeddings()] == ["bob"]
