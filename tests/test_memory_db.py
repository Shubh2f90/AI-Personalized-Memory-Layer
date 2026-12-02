"""Tests for memory_db: unit checks (always run) and Postgres checks (when TEST_DATABASE_URL is set)."""

import os
import uuid
import psycopg
import pytest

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


def test_init_db_issues_idempotent_ddl_with_constraints_and_indexes(monkeypatch):
    """init_db should issue IF NOT EXISTS DDL for users, messages, facts, and indexes."""
    cursor = _FakeCursor()
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor))

    store.init_db()
    store.init_db()

    all_sql = "\n".join(sql for sql, _ in cursor.executed)
    assert "CREATE TABLE IF NOT EXISTS users" in all_sql
    assert "CREATE TABLE IF NOT EXISTS messages" in all_sql
    assert "CREATE TABLE IF NOT EXISTS facts" in all_sql
    assert "CONSTRAINT uq_facts_user_normalized UNIQUE (user_id, normalized_fact)" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_messages_user_id" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_messages_created_at" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_facts_user_id" in all_sql
    assert "CREATE INDEX IF NOT EXISTS idx_facts_created_at" in all_sql


def test_save_fact_passes_normalized_fact_and_handles_conflict(monkeypatch):
    """save_fact should return True when inserted and False on conflict."""
    cursor_insert = _FakeCursor(results=[{"id": 42}])
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor_insert))

    assert store.save_fact("alice", "  Likes  Tea ", source_message_id=7, confidence=0.9) is True
    insert_sql, insert_params = cursor_insert.executed[-1]
    assert "ON CONFLICT (user_id, normalized_fact) DO NOTHING" in insert_sql
    assert insert_params == ("alice", "Likes  Tea", "likes tea", 7, 0.9)

    cursor_dup = _FakeCursor(results=[])
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor_dup))
    assert store.save_fact("alice", "likes tea") is False


def test_delete_fact_scopes_to_user_id(monkeypatch):
    """delete_fact SQL must include both fact_id and user_id."""
    cursor = _FakeCursor(rowcount=0)
    store = memory_db.MemoryStore("postgresql://fake/db")
    monkeypatch.setattr(store, "get_connection", lambda: _FakeConn(cursor))

    assert store.delete_fact("bob", 1) is False
    sql, params = cursor.executed[-1]
    assert "WHERE id = %s AND user_id = %s" in sql
    assert params == (1, "bob")


def test_per_user_isolation_and_uniqueness_in_store(store):
    """Two users must never see, overwrite, or delete each other's facts or messages."""
    store.save_message("alice", "user", "Alice secret")
    store.save_message("bob", "user", "Bob secret")

    assert store.save_fact("alice", "Prefers Python") is True
    assert store.save_fact("alice", "  prefers   python ") is False
    assert store.save_fact("bob", "Prefers Python") is True
    assert store.save_fact("bob", "Uses Neovim") is True

    assert [m["content"] for m in store.get_recent_messages("alice")] == ["Alice secret"]
    assert [m["content"] for m in store.get_recent_messages("bob")] == ["Bob secret"]
    assert store.get_all_facts("alice") == ["Prefers Python"]
    assert store.get_all_facts("bob") == ["Prefers Python", "Uses Neovim"]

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
def test_postgres_integration_isolation_uniqueness_and_idempotency():
    """Verify real PostgreSQL schema, idempotent init_db, uniqueness, and user isolation."""
    db_url = os.environ["TEST_DATABASE_URL"]
    schema = f"test_phase1_{uuid.uuid4().hex[:12]}"

    class SchemaScopedStore(memory_db.MemoryStore):
        """MemoryStore pinned to an isolated temporary test schema."""

        def get_connection(self) -> psycopg.Connection:
            """Open connection and pin search_path to the temporary test schema."""
            conn = super().get_connection()
            conn.execute(f"SET search_path TO {schema}")
            return conn

    with psycopg.connect(db_url) as setup_conn:
        setup_conn.execute(f"CREATE SCHEMA {schema}")

    try:
        pg_store = SchemaScopedStore(db_url)
        pg_store.init_db()
        pg_store.init_db()  # idempotency check

        msg_id = pg_store.save_message("alice", "user", "I live in Pune")
        assert pg_store.save_fact("alice", "Lives in Pune", source_message_id=msg_id) is True
        assert pg_store.save_fact("alice", "  lives   in pune ") is False
        assert pg_store.save_fact("bob", "Lives in Pune") is True

        assert pg_store.get_all_facts("alice") == ["Lives in Pune"]
        assert pg_store.get_all_facts("bob") == ["Lives in Pune"]

        bob_id = pg_store.get_facts_with_ids("bob")[0][0]
        assert pg_store.delete_fact("alice", bob_id) is False
        assert pg_store.get_all_facts("bob") == ["Lives in Pune"]
    finally:
        with psycopg.connect(db_url) as teardown_conn:
            teardown_conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
