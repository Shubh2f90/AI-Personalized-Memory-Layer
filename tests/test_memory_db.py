"""Tests for memory_db: unit checks (always run) and Postgres+pgvector checks (when TEST_DATABASE_URL is set)."""

import os
import uuid
import psycopg
import pytest

import embeddings
import memory_db


class _FakeCursor:
    """Minimal cursor double that records executed SQL and params."""

    def __init__(self, results=None, rowcount=0):
        """Store canned fetchone/fetchall results and rowcount."""
        self.executed: list[tuple[str, tuple | None]] = []
        self._results = list(results or [])
        self.rowcount = rowcount

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, *args):
        """Exit context manager."""
        return False

    def execute(self, sql, params=None):
        """Record SQL statement and bound parameters."""
        self.executed.append((sql, params))

    def fetchone(self):
        """Return next canned single row or None."""
        return self._results.pop(0) if self._results else None

    def fetchall(self):
        """Return all canned rows."""
        rows = list(self._results)
        self._results.clear()
        return rows


class _FakeConn:
    """Minimal connection double returning a shared _FakeCursor."""

    def __init__(self, cursor: _FakeCursor):
        """Wrap a _FakeCursor instance."""
        self._cursor = cursor

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, *args):
        """Exit context manager."""
        return False

    def cursor(self):
        """Return the fake cursor."""
        return self._cursor


def test_normalize_fact_trims_collapses_and_lowercases():
    """normalize_fact should strip outer space, collapse inner whitespace, and lowercase."""
    assert memory_db.normalize_fact("  Likes   Short\tAnswers \n") == "likes short answers"


def test_missing_database_url_raises_clear_error(monkeypatch):
    """Connecting without DATABASE_URL should raise a clear RuntimeError."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    store = memory_db.MemoryStore()
    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        store.get_connection()


def test_blank_user_id_rejected(store):
    """Empty or whitespace-only user_id must raise ValueError."""
    with pytest.raises(ValueError, match="user_id"):
        store.get_all_facts("   ")


def test_format_vector_validates_dimension():
    """_format_vector should reject vectors whose length is not 384."""
    with pytest.raises(ValueError, match="dimension"):
        memory_db._format_vector([0.1, 0.2])


def test_init_db_issues_idempotent_ddl_with_pgvector_and_indexes(monkeypatch):
    """init_db should enable pgvector, add embedding column, and create HNSW index."""
    cursor = _FakeCursor()
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor))

    store.init_db()
    store.init_db()

    all_sql = "\n".join(sql for sql, _ in cursor.executed)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in all_sql
    assert "CREATE TABLE IF NOT EXISTS users" in all_sql
    assert "CREATE TABLE IF NOT EXISTS messages" in all_sql
    assert "CREATE TABLE IF NOT EXISTS facts" in all_sql
    assert f"embedding vector({embeddings.EMBEDDING_DIM})" in all_sql
    assert f"ALTER TABLE facts ADD COLUMN IF NOT EXISTS embedding vector({embeddings.EMBEDDING_DIM})" in all_sql
    assert "CONSTRAINT uq_facts_user_normalized UNIQUE (user_id, normalized_fact)" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_messages_user_id" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_messages_created_at" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_facts_user_id" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_facts_created_at" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_facts_embedding_hnsw" in all_sql


def test_save_fact_passes_normalized_fact_and_embedding(monkeypatch):
    """save_fact should serialize vector embeddings and return True/False on conflict."""
    cursor_insert = _FakeCursor(results=[{"id": 42}])
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor_insert))

    vec = [0.0] * embeddings.EMBEDDING_DIM
    vec[0] = 1.0
    assert (
        store.save_fact(
            "alice", "  Likes  Tea ", source_message_id=7, confidence=0.9, embedding=vec
        )
        is True
    )
    insert_sql, insert_params = cursor_insert.executed[-1]
    assert "ON CONFLICT (user_id, normalized_fact) DO NOTHING" in insert_sql
    assert insert_params[:5] == ("alice", "Likes  Tea", "likes tea", 7, 0.9)
    assert insert_params[5].startswith("[1.0,")

    cursor_dup = _FakeCursor(results=[])
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor_dup))
    assert store.save_fact("alice", "likes tea") is False


def test_search_relevant_facts_issues_cosine_distance_query(monkeypatch):
    """search_relevant_facts should order by pgvector cosine distance <=> scoped by user_id."""
    cursor = _FakeCursor(results=[{"id": 1, "fact": "likes sql", "similarity": 0.92}])
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor))

    query_vec = [0.0] * embeddings.EMBEDDING_DIM
    query_vec[0] = 1.0
    rows = store.search_relevant_facts("alice", query_vec, top_k=3)

    assert rows == [{"id": 1, "fact": "likes sql", "similarity": 0.92}]
    sql, params = cursor.executed[-1]
    assert "<=>" in sql
    assert "WHERE user_id = %s AND embedding IS NOT NULL" in sql
    assert params[1] == "alice"
    assert params[3] == 3


def test_delete_fact_scopes_to_user_id(monkeypatch):
    """delete_fact SQL must include both fact_id and user_id."""
    cursor = _FakeCursor(rowcount=0)
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor))

    assert store.delete_fact("bob", 1) is False
    sql, params = cursor.executed[-1]
    assert "WHERE id = %s AND user_id = %s" in sql
    assert params == (1, "bob")


def test_per_user_isolation_and_uniqueness_in_store(store, fake_embeddings):
    """Two users must never see, overwrite, or delete each other's facts or messages."""
    store.save_message("alice", "user", "Alice secret")
    store.save_message("bob", "user", "Bob secret")

    assert store.save_fact("alice", "Prefers Python", embedding=fake_embeddings("Prefers Python")) is True
    assert store.save_fact("alice", "  prefers   python ") is False
    assert store.save_fact("bob", "Prefers Python", embedding=fake_embeddings("Prefers Python")) is True
    assert store.save_fact("bob", "Uses Neovim", embedding=fake_embeddings("Uses Neovim")) is True

    assert [m["content"] for m in store.get_recent_messages("alice")] == ["Alice secret"]
    assert [m["content"] for m in store.get_recent_messages("bob")] == ["Bob secret"]
    assert store.get_all_facts("alice") == ["Prefers Python"]
    assert store.get_all_facts("bob") == ["Prefers Python", "Uses Neovim"]

    alice_hits = store.search_relevant_facts("alice", fake_embeddings("Neovim"), top_k=5)
    assert [h["fact"] for h in alice_hits] == ["Prefers Python"]

    bob_fact_id = store.get_facts_with_ids("bob")[0][0]
    assert store.delete_fact("alice", bob_fact_id) is False
    assert store.get_all_facts("bob") == ["Prefers Python", "Uses Neovim"]


def test_messages_come_back_oldest_first_and_respect_limit(store):
    """get_recent_messages returns the last N messages for a user, oldest first."""
    for i in range(5):
        store.save_message("alice", "user", f"msg {i}")

    recent = store.get_recent_messages("alice", limit=3)
    assert [m["content"] for m in recent] == ["msg 2", "msg 3", "msg 4"]


def test_clear_facts_only_clears_target_user(store):
    """clear_facts removes only the specified user's facts."""
    store.save_fact("alice", "a")
    store.save_fact("alice", "b")
    store.save_fact("bob", "c")

    assert store.clear_facts("alice") == 2
    assert store.get_all_facts("alice") == []
    assert store.get_all_facts("bob") == ["c"]


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="Set TEST_DATABASE_URL to run live PostgreSQL integration tests.",
)
def test_postgres_integration_isolation_uniqueness_and_pgvector():
    """Verify real PostgreSQL + pgvector schema, idempotent init_db, uniqueness, and user isolation."""
    db_url = os.environ["TEST_DATABASE_URL"]
    schema = f"test_phase2_{uuid.uuid4().hex[:12]}"

    class SchemaScopedStore(memory_db.MemoryStore):
        """MemoryStore pinned to an isolated temporary test schema + public for vector operators."""

        def get_connection(self) -> psycopg.Connection:
            """Open connection and pin search_path to the temporary test schema and public."""
            conn = super().get_connection()
            conn.execute(f"SET search_path TO {schema}, public")
            return conn

    with psycopg.connect(db_url) as setup_conn:
        setup_conn.execute(f"CREATE SCHEMA {schema}")

    try:
        pg_store = SchemaScopedStore(db_url)
        pg_store.init_db()
        pg_store.init_db()  # idempotency check

        v1 = [0.0] * embeddings.EMBEDDING_DIM
        v1[0] = 1.0
        v2 = [0.0] * embeddings.EMBEDDING_DIM
        v2[1] = 1.0

        msg_id = pg_store.save_message("alice", "user", "I am allergic to peanuts")
        assert pg_store.save_fact(
            "alice", "Allergic to peanuts", source_message_id=msg_id, embedding=v1
        ) is True
        assert pg_store.save_fact("alice", "  allergic   to peanuts ") is False
        assert pg_store.save_fact("alice", "Prefers dark mode", embedding=v2) is True
        assert pg_store.save_fact("bob", "Allergic to peanuts", embedding=v1) is True

        hits = pg_store.search_relevant_facts("alice", v1, top_k=1)
        assert len(hits) == 1
        assert hits[0]["fact"] == "Allergic to peanuts"
        assert hits[0]["similarity"] > 0.99

        alice_fact_id = hits[0]["id"]
        assert pg_store.reinforce_fact("alice", alice_fact_id, boost=0.0) == pytest.approx(1.0)
        decayed = pg_store.decay_fact("alice", alice_fact_id, penalty=0.9)
        assert decayed is not None and decayed["archived"] is True

        gid = pg_store.save_goal("alice", "Ship production API", priority="high", embedding=v1)
        assert gid is not None
        assert pg_store.update_goal_status("alice", gid, "completed") is True

        bob_id = pg_store.get_facts_with_ids("bob")[0][0]
        assert pg_store.delete_fact("alice", bob_id) is False
    finally:
        with psycopg.connect(db_url) as teardown_conn:
            teardown_conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_confidence_reinforce_and_decay_archives_below_threshold(store, fake_embeddings):
    """reinforce_fact boosts confidence up to 1.0; decay_fact archives low-confidence facts."""
    store.save_fact(
        "alice",
        "Uses PostgreSQL",
        confidence=0.5,
        embedding=fake_embeddings("Uses PostgreSQL"),
    )
    fid = store.get_facts_with_ids("alice")[0][0]

    new_conf = store.reinforce_fact("alice", fid, boost=0.3)
    assert new_conf == pytest.approx(0.8)
    assert store.get_facts_detailed("alice")[0]["reinforcement_count"] == 2

    d1 = store.decay_fact("alice", fid, penalty=0.4)
    assert d1 == {"id": fid, "confidence": pytest.approx(0.4), "archived": False}
    assert store.get_all_facts("alice") == ["Uses PostgreSQL"]

    d2 = store.decay_fact("alice", fid, penalty=0.3)
    assert d2["archived"] is True
    assert store.get_all_facts("alice") == []
    assert store.search_relevant_facts("alice", fake_embeddings("PostgreSQL")) == []


def test_goal_tracking_lifecycle_and_user_isolation(store, fake_embeddings):
    """Goals support per-user creation, deduplication, priority sorting, and completion."""
    g1 = store.save_goal(
        "alice",
        "Deploy app to Render",
        priority="high",
        embedding=fake_embeddings("Deploy app to Render"),
    )
    g_dup = store.save_goal("alice", "  deploy   app to render ")
    g2 = store.save_goal(
        "alice",
        "Read pgvector docs",
        priority="low",
        embedding=fake_embeddings("Read pgvector docs"),
    )
    g_bob = store.save_goal("bob", "Learn Rust", priority="high")

    assert g1 is not None and g_dup is None and g2 is not None and g_bob is not None
    active = store.get_active_goals("alice")
    assert [g["goal"] for g in active] == ["Deploy app to Render", "Read pgvector docs"]

    assert store.update_goal_status("alice", g_bob, "completed") is False
    assert store.update_goal_status("alice", g1, "completed") is True
    assert [g["goal"] for g in store.get_active_goals("alice")] == ["Read pgvector docs"]
    assert store.delete_goal("alice", g2) is True
    assert store.get_active_goals("alice") == []
