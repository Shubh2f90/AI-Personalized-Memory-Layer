"""
memory_db.py
Handles all storage and retrieval of per-user conversation memory using PostgreSQL.

All SQL lives exclusively in this module. Other layers (chat_engine.py, main.py,
api.py, app.py) interact with memory only through MemoryStore or the module-level
helper functions below.
"""

import os
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

load_dotenv()

_MISSING_DB_URL_MSG = (
    "DATABASE_URL is not set. Set it in your environment or .env file "
    '(e.g. $env:DATABASE_URL="postgresql://user:pass@host/db?sslmode=require").'
)


def normalize_fact(fact: str) -> str:
    """Normalize a fact string for deduplication (trim, collapse spaces, lowercase)."""
    return " ".join(fact.strip().split()).lower()


def _validate_user_id(user_id: str) -> str:
    """Validate and normalize a user_id, raising ValueError if blank."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string.")
    return user_id.strip()


class MemoryStore:
    """PostgreSQL-backed store for per-user messages and durable facts."""

    def __init__(self, database_url: str | None = None):
        """Configure the store without opening a connection at import time."""
        self._database_url = database_url

    def _get_database_url(self) -> str:
        """Return the configured DATABASE_URL or raise a clear error if missing."""
        url = self._database_url or os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError(_MISSING_DB_URL_MSG)
        return url

    def get_connection(self) -> psycopg.Connection:
        """Open a PostgreSQL connection returning rows as dictionaries."""
        return psycopg.connect(self._get_database_url(), row_factory=dict_row)

    def init_db(self) -> None:
        """Create tables, constraints, and indexes idempotently."""
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS messages (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS facts (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                fact TEXT NOT NULL,
                normalized_fact TEXT NOT NULL,
                source_message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,
                confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT uq_facts_user_normalized UNIQUE (user_id, normalized_fact)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages (user_id)",
            "CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages (created_at)",
            "CREATE INDEX IF NOT EXISTS idx_messages_user_created_at ON messages (user_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_facts_user_id ON facts (user_id)",
            "CREATE INDEX IF NOT EXISTS idx_facts_created_at ON facts (created_at)",
            "CREATE INDEX IF NOT EXISTS idx_facts_user_created_at ON facts (user_id, created_at)",
        ]
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                for stmt in ddl_statements:
                    cur.execute(stmt)

    def _ensure_user_row(self, cur: psycopg.Cursor, user_id: str) -> None:
        """Insert a user row inside an active cursor if it does not already exist."""
        cur.execute(
            "INSERT INTO users (id) VALUES (%s) ON CONFLICT (id) DO NOTHING",
            (user_id,),
        )

    def ensure_user(self, user_id: str) -> str:
        """Ensure a user exists in the users table and return the cleaned user_id."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                self._ensure_user_row(cur, uid)
        return uid

    def save_message(self, user_id: str, role: str, content: str) -> int:
        """Save a single message for a user and return the inserted message id."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                self._ensure_user_row(cur, uid)
                cur.execute(
                    """
                    INSERT INTO messages (user_id, role, content)
                    VALUES (%s, %s, %s)
                    RETURNING id
                    """,
                    (uid, role, content),
                )
                row = cur.fetchone()
        return int(row["id"])

    def get_recent_messages(self, user_id: str, limit: int = 10) -> list[dict[str, str]]:
        """Fetch the last N messages for a user, ordered oldest first."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE user_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (uid, limit),
                )
                rows = cur.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def save_fact(
        self,
        user_id: str,
        fact: str,
        source_message_id: int | None = None,
        confidence: float = 1.0,
    ) -> bool:
        """Save a durable fact for a user, ignoring duplicates per normalized fact.

        Returns True if a new row was inserted, or False if it was blank or a duplicate.
        """
        uid = _validate_user_id(user_id)
        clean_fact = fact.strip()
        if not clean_fact:
            return False
        norm = normalize_fact(clean_fact)

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                self._ensure_user_row(cur, uid)
                cur.execute(
                    """
                    INSERT INTO facts (user_id, fact, normalized_fact, source_message_id, confidence)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (user_id, normalized_fact) DO NOTHING
                    RETURNING id
                    """,
                    (uid, clean_fact, norm, source_message_id, confidence),
                )
                row = cur.fetchone()
        return row is not None

    def get_all_facts(self, user_id: str) -> list[str]:
        """Fetch all stored facts for a user, oldest first."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT fact FROM facts WHERE user_id = %s ORDER BY id ASC",
                    (uid,),
                )
                rows = cur.fetchall()
        return [r["fact"] for r in rows]

    def get_facts_with_ids(self, user_id: str) -> list[tuple[int, str]]:
        """Fetch (id, fact) tuples for a user so callers can display and delete them."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, fact FROM facts WHERE user_id = %s ORDER BY id ASC",
                    (uid,),
                )
                rows = cur.fetchall()
        return [(int(r["id"]), r["fact"]) for r in rows]

    def delete_fact(self, user_id: str, fact_id: int) -> bool:
        """Delete one fact belonging to user_id. Returns True if a row was removed."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM facts WHERE id = %s AND user_id = %s",
                    (fact_id, uid),
                )
                return cur.rowcount == 1

    def clear_facts(self, user_id: str) -> int:
        """Delete all stored facts belonging to user_id. Returns how many were removed."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM facts WHERE user_id = %s", (uid,))
                return cur.rowcount


# --- Module-level shortcuts -------------------------------------------------
_store = MemoryStore()


def init_db() -> None:
    """Create database tables and indexes if missing."""
    _store.init_db()


def ensure_user(user_id: str) -> str:
    """Forward to MemoryStore.ensure_user."""
    return _store.ensure_user(user_id)


def save_message(user_id: str, role: str, content: str) -> int:
    """Forward to MemoryStore.save_message."""
    return _store.save_message(user_id, role, content)


def get_recent_messages(user_id: str, limit: int = 10) -> list[dict[str, str]]:
    """Forward to MemoryStore.get_recent_messages."""
    return _store.get_recent_messages(user_id, limit)


def save_fact(
    user_id: str,
    fact: str,
    source_message_id: int | None = None,
    confidence: float = 1.0,
) -> bool:
    """Forward to MemoryStore.save_fact."""
    return _store.save_fact(
        user_id, fact, source_message_id=source_message_id, confidence=confidence
    )


def get_all_facts(user_id: str) -> list[str]:
    """Forward to MemoryStore.get_all_facts."""
    return _store.get_all_facts(user_id)


def get_facts_with_ids(user_id: str) -> list[tuple[int, str]]:
    """Forward to MemoryStore.get_facts_with_ids."""
    return _store.get_facts_with_ids(user_id)


def delete_fact(user_id: str, fact_id: int) -> bool:
    """Forward to MemoryStore.delete_fact."""
    return _store.delete_fact(user_id, fact_id)


def clear_facts(user_id: str) -> int:
    """Forward to MemoryStore.clear_facts."""
    return _store.clear_facts(user_id)
