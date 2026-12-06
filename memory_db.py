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
from pgvector import Vector
from psycopg.rows import dict_row

from embeddings import EMBEDDING_DIM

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


def _format_vector(embedding: list[float] | None) -> str | None:
    """Validate embedding dimension and format as a pgvector text literal."""
    if embedding is None:
        return None
    if len(embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding of dimension {EMBEDDING_DIM}, got {len(embedding)}."
        )
    return Vector(embedding).to_text()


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
        """Create extension, tables, constraints, and indexes idempotently."""
        ddl_statements = [
            "CREATE EXTENSION IF NOT EXISTS vector",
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
            f"""
            CREATE TABLE IF NOT EXISTS facts (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                fact TEXT NOT NULL,
                normalized_fact TEXT NOT NULL,
                source_message_id BIGINT REFERENCES messages(id) ON DELETE SET NULL,
                confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                embedding vector({EMBEDDING_DIM}),
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                CONSTRAINT uq_facts_user_normalized UNIQUE (user_id, normalized_fact)
            )
            """,
            f"ALTER TABLE facts ADD COLUMN IF NOT EXISTS embedding vector({EMBEDDING_DIM})",
            "CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages (user_id)",
            "CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages (created_at)",
            "CREATE INDEX IF NOT EXISTS idx_messages_user_created_at ON messages (user_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_facts_user_id ON facts (user_id)",
            "CREATE INDEX IF NOT EXISTS idx_facts_created_at ON facts (created_at)",
            "CREATE INDEX IF NOT EXISTS idx_facts_user_created_at ON facts (user_id, created_at)",
            "CREATE INDEX IF NOT EXISTS idx_facts_embedding_hnsw ON facts USING hnsw (embedding vector_cosine_ops)",
            """
            CREATE TABLE IF NOT EXISTS extraction_watermarks (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                last_processed_message_id BIGINT NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS pipeline_runs (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT REFERENCES users(id) ON DELETE SET NULL,
                started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                finished_at TIMESTAMPTZ,
                rows_read INTEGER NOT NULL DEFAULT 0,
                facts_written INTEGER NOT NULL DEFAULT 0,
                facts_rejected INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                error TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started_at ON pipeline_runs (started_at DESC)",
            "CREATE INDEX IF NOT EXISTS idx_pipeline_runs_user_id ON pipeline_runs (user_id)",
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
        embedding: list[float] | None = None,
    ) -> bool:
        """Save a durable fact and optional embedding for a user, ignoring duplicates.

        Returns True if a new row was inserted, or False if it was blank or a duplicate.
        """
        uid = _validate_user_id(user_id)
        clean_fact = fact.strip()
        if not clean_fact:
            return False
        norm = normalize_fact(clean_fact)
        vec_str = _format_vector(embedding)

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                self._ensure_user_row(cur, uid)
                cur.execute(
                    """
                    INSERT INTO facts (
                        user_id, fact, normalized_fact, source_message_id, confidence, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (user_id, normalized_fact) DO NOTHING
                    RETURNING id
                    """,
                    (uid, clean_fact, norm, source_message_id, confidence, vec_str),
                )
                row = cur.fetchone()
        return row is not None

    def search_relevant_facts(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, object]]:
        """Return the top-k facts for user_id ranked by cosine similarity."""
        uid = _validate_user_id(user_id)
        if top_k <= 0:
            return []
        vec_str = _format_vector(query_embedding)
        if vec_str is None:
            raise ValueError("query_embedding must not be None.")

        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, fact, 1 - (embedding <=> %s::vector) AS similarity
                    FROM facts
                    WHERE user_id = %s AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector ASC, id ASC
                    LIMIT %s
                    """,
                    (vec_str, uid, vec_str, top_k),
                )
                rows = cur.fetchall()
        return [
            {
                "id": int(r["id"]),
                "fact": r["fact"],
                "similarity": float(r["similarity"]),
            }
            for r in rows
        ]

    def get_facts_missing_embeddings(
        self, user_id: str | None = None
    ) -> list[dict[str, object]]:
        """Fetch facts whose embedding is NULL, optionally filtered to one user_id."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                if user_id is not None:
                    uid = _validate_user_id(user_id)
                    cur.execute(
                        """
                        SELECT id, user_id, fact
                        FROM facts
                        WHERE user_id = %s AND embedding IS NULL
                        ORDER BY id ASC
                        """,
                        (uid,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, user_id, fact
                        FROM facts
                        WHERE embedding IS NULL
                        ORDER BY id ASC
                        """
                    )
                rows = cur.fetchall()
        return [
            {"id": int(r["id"]), "user_id": r["user_id"], "fact": r["fact"]}
            for r in rows
        ]

    def update_fact_embedding(
        self, user_id: str, fact_id: int, embedding: list[float]
    ) -> bool:
        """Store an embedding vector for an existing fact owned by user_id."""
        uid = _validate_user_id(user_id)
        vec_str = _format_vector(embedding)
        if vec_str is None:
            raise ValueError("embedding must not be None.")
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE facts
                    SET embedding = %s::vector
                    WHERE id = %s AND user_id = %s
                    """,
                    (vec_str, fact_id, uid),
                )
                return cur.rowcount == 1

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

    def get_extraction_watermark(self, user_id: str) -> int:
        """Return the last processed message id for user_id (0 if never extracted)."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT last_processed_message_id
                    FROM extraction_watermarks
                    WHERE user_id = %s
                    """,
                    (uid,),
                )
                row = cur.fetchone()
        return int(row["last_processed_message_id"]) if row else 0

    def set_extraction_watermark(self, user_id: str, last_message_id: int) -> None:
        """Persist the latest processed message watermark for user_id monotonically."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                self._ensure_user_row(cur, uid)
                cur.execute(
                    """
                    INSERT INTO extraction_watermarks (user_id, last_processed_message_id, updated_at)
                    VALUES (%s, %s, NOW())
                    ON CONFLICT (user_id) DO UPDATE
                    SET last_processed_message_id = GREATEST(
                            extraction_watermarks.last_processed_message_id,
                            EXCLUDED.last_processed_message_id
                        ),
                        updated_at = NOW()
                    """,
                    (uid, last_message_id),
                )

    def get_messages_since(
        self, user_id: str, after_message_id: int, limit: int = 100
    ) -> list[dict[str, object]]:
        """Fetch messages for user_id with id > after_message_id, oldest first."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, role, content, created_at
                    FROM messages
                    WHERE user_id = %s AND id > %s
                    ORDER BY id ASC
                    LIMIT %s
                    """,
                    (uid, after_message_id, limit),
                )
                rows = cur.fetchall()
        return [
            {
                "id": int(r["id"]),
                "role": r["role"],
                "content": r["content"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_pipeline_run(
        self,
        user_id: str | None,
        started_at,
        finished_at,
        rows_read: int,
        facts_written: int,
        facts_rejected: int,
        status: str,
        error: str | None = None,
    ) -> int:
        """Insert a pipeline_runs audit row and return its generated id."""
        uid = _validate_user_id(user_id) if user_id is not None else None
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                if uid is not None:
                    self._ensure_user_row(cur, uid)
                cur.execute(
                    """
                    INSERT INTO pipeline_runs (
                        user_id, started_at, finished_at, rows_read,
                        facts_written, facts_rejected, status, error
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        uid,
                        started_at,
                        finished_at,
                        rows_read,
                        facts_written,
                        facts_rejected,
                        status,
                        error,
                    ),
                )
                row = cur.fetchone()
        return int(row["id"])

    def get_pipeline_runs(
        self, user_id: str | None = None, limit: int = 20
    ) -> list[dict[str, object]]:
        """Fetch recent pipeline_runs rows, newest first."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                if user_id is not None:
                    uid = _validate_user_id(user_id)
                    cur.execute(
                        """
                        SELECT id, user_id, started_at, finished_at, rows_read,
                               facts_written, facts_rejected, status, error
                        FROM pipeline_runs
                        WHERE user_id = %s
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (uid, limit),
                    )
                else:
                    cur.execute(
                        """
                        SELECT id, user_id, started_at, finished_at, rows_read,
                               facts_written, facts_rejected, status, error
                        FROM pipeline_runs
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (limit,),
                    )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def list_users(self) -> list[str]:
        """Return all known user_ids sorted alphabetically."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users ORDER BY id ASC")
                rows = cur.fetchall()
        return [r["id"] for r in rows]

    def get_messages_for_user(
        self, user_id: str, limit: int = 50
    ) -> list[dict[str, object]]:
        """Fetch recent messages with metadata for user_id, newest last."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, user_id, role, content, created_at
                    FROM messages
                    WHERE user_id = %s
                    ORDER BY id DESC
                    LIMIT %s
                    """,
                    (uid, limit),
                )
                rows = cur.fetchall()
        return [dict(r) for r in reversed(rows)]

    def get_facts_detailed(self, user_id: str) -> list[dict[str, object]]:
        """Fetch facts with metadata (source_message_id, confidence, embedding status)."""
        uid = _validate_user_id(user_id)
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, user_id, fact, source_message_id, confidence,
                           (embedding IS NOT NULL) AS has_embedding, created_at
                    FROM facts
                    WHERE user_id = %s
                    ORDER BY id ASC
                    """,
                    (uid,),
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def ping(self) -> bool:
        """Run a lightweight SELECT 1 check to verify PostgreSQL connectivity."""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone() is not None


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
    embedding: list[float] | None = None,
) -> bool:
    """Forward to MemoryStore.save_fact."""
    return _store.save_fact(
        user_id,
        fact,
        source_message_id=source_message_id,
        confidence=confidence,
        embedding=embedding,
    )


def search_relevant_facts(
    user_id: str,
    query_embedding: list[float],
    top_k: int = 5,
) -> list[dict[str, object]]:
    """Forward to MemoryStore.search_relevant_facts."""
    return _store.search_relevant_facts(user_id, query_embedding, top_k=top_k)


def get_facts_missing_embeddings(user_id: str | None = None) -> list[dict[str, object]]:
    """Forward to MemoryStore.get_facts_missing_embeddings."""
    return _store.get_facts_missing_embeddings(user_id=user_id)


def update_fact_embedding(
    user_id: str, fact_id: int, embedding: list[float]
) -> bool:
    """Forward to MemoryStore.update_fact_embedding."""
    return _store.update_fact_embedding(user_id, fact_id, embedding)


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


def get_extraction_watermark(user_id: str) -> int:
    """Forward to MemoryStore.get_extraction_watermark."""
    return _store.get_extraction_watermark(user_id)


def set_extraction_watermark(user_id: str, last_message_id: int) -> None:
    """Forward to MemoryStore.set_extraction_watermark."""
    _store.set_extraction_watermark(user_id, last_message_id)


def get_messages_since(
    user_id: str, after_message_id: int, limit: int = 100
) -> list[dict[str, object]]:
    """Forward to MemoryStore.get_messages_since."""
    return _store.get_messages_since(user_id, after_message_id, limit=limit)


def record_pipeline_run(
    user_id: str | None,
    started_at,
    finished_at,
    rows_read: int,
    facts_written: int,
    facts_rejected: int,
    status: str,
    error: str | None = None,
) -> int:
    """Forward to MemoryStore.record_pipeline_run."""
    return _store.record_pipeline_run(
        user_id,
        started_at,
        finished_at,
        rows_read,
        facts_written,
        facts_rejected,
        status,
        error=error,
    )


def get_pipeline_runs(
    user_id: str | None = None, limit: int = 20
) -> list[dict[str, object]]:
    """Forward to MemoryStore.get_pipeline_runs."""
    return _store.get_pipeline_runs(user_id=user_id, limit=limit)


def list_users() -> list[str]:
    """Forward to MemoryStore.list_users."""
    return _store.list_users()


def get_messages_for_user(
    user_id: str, limit: int = 50
) -> list[dict[str, object]]:
    """Forward to MemoryStore.get_messages_for_user."""
    return _store.get_messages_for_user(user_id, limit=limit)


def get_facts_detailed(user_id: str) -> list[dict[str, object]]:
    """Forward to MemoryStore.get_facts_detailed."""
    return _store.get_facts_detailed(user_id)


def ping() -> bool:
    """Forward to MemoryStore.ping."""
    return _store.ping()
