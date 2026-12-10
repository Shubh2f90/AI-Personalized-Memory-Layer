"""Shared pytest fixtures for testing chat_engine, extractor, API, CLI, and memory_db."""

from datetime import datetime, timezone
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import embeddings  # noqa: E402
import memory_db  # noqa: E402


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def deterministic_embed(text: str) -> list[float]:
    """Produce a deterministic 384-d unit vector with topic buckets for fast tests."""
    vec = [0.0] * embeddings.EMBEDDING_DIM
    tokens = text.lower().split()
    topic_buckets = {
        "peanut": 0,
        "peanuts": 0,
        "allergy": 0,
        "allergic": 0,
        "snacks": 0,
        "sql": 1,
        "postgres": 1,
        "data": 1,
        "pandas": 1,
        "python": 2,
        "rust": 3,
        "dark": 4,
        "mode": 4,
        "tea": 5,
        "coffee": 5,
    }
    for tok in tokens:
        clean = tok.strip(".,?!:;\"'()[]")
        if not clean:
            continue
        idx = topic_buckets.get(clean, 10 + (sum(ord(c) for c in clean) % 300))
        vec[idx] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class InMemoryStore:
    """In-memory stand-in for MemoryStore so tests run fast without PostgreSQL."""

    def __init__(self):
        """Initialize empty per-user storage structures."""
        self.users: set[str] = set()
        self.messages: list[dict] = []
        self.facts: list[dict] = []
        self.goals: list[dict] = []
        self.watermarks: dict[str, int] = {}
        self.pipeline_runs: list[dict] = []
        self._msg_seq = 0
        self._fact_seq = 0
        self._goal_seq = 0
        self._run_seq = 0

    def init_db(self) -> None:
        """No-op schema initialization for the in-memory store."""
        return None

    def ensure_user(self, user_id: str) -> str:
        """Validate and register a user_id."""
        uid = memory_db._validate_user_id(user_id)
        self.users.add(uid)
        return uid

    def save_message(self, user_id: str, role: str, content: str) -> int:
        """Save a message for user_id and return its synthetic id."""
        uid = self.ensure_user(user_id)
        self._msg_seq += 1
        self.messages.append(
            {
                "id": self._msg_seq,
                "user_id": uid,
                "role": role,
                "content": content,
                "created_at": datetime.now(timezone.utc),
            }
        )
        return self._msg_seq

    def get_recent_messages(self, user_id: str, limit: int = 10) -> list[dict[str, str]]:
        """Return the last N messages for user_id, oldest first."""
        uid = memory_db._validate_user_id(user_id)
        user_msgs = [m for m in self.messages if m["user_id"] == uid]
        return [
            {"role": m["role"], "content": m["content"]} for m in user_msgs[-limit:]
        ]

    def save_fact(
        self,
        user_id: str,
        fact: str,
        source_message_id: int | None = None,
        confidence: float = 1.0,
        embedding: list[float] | None = None,
    ) -> bool:
        """Save a fact and optional embedding for user_id unless blank or duplicate."""
        uid = self.ensure_user(user_id)
        clean = fact.strip()
        if not clean:
            return False
        norm = memory_db.normalize_fact(clean)
        if any(
            f["user_id"] == uid and f["normalized_fact"] == norm for f in self.facts
        ):
            return False
        if embedding is not None and len(embedding) != embeddings.EMBEDDING_DIM:
            raise ValueError("Invalid embedding dimension")
        self._fact_seq += 1
        now = datetime.now(timezone.utc)
        self.facts.append(
            {
                "id": self._fact_seq,
                "user_id": uid,
                "fact": clean,
                "normalized_fact": norm,
                "source_message_id": source_message_id,
                "confidence": confidence,
                "reinforcement_count": 1,
                "is_active": True,
                "embedding": list(embedding) if embedding is not None else None,
                "created_at": now,
                "last_reinforced_at": now,
            }
        )
        return True

    def search_relevant_facts(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, object]]:
        """Return the top-k active facts for user_id ranked by cosine similarity & confidence."""
        uid = memory_db._validate_user_id(user_id)
        if top_k <= 0:
            return []
        scored = []
        for f in self.facts:
            if f["user_id"] == uid and f["is_active"] and f["embedding"] is not None:
                sim = _cosine_similarity(query_embedding, f["embedding"])
                dist = (1.0 - sim) / max(float(f["confidence"]), 0.2)
                scored.append(
                    {
                        "_dist": dist,
                        "id": f["id"],
                        "fact": f["fact"],
                        "similarity": sim,
                        "confidence": f["confidence"],
                    }
                )
        scored.sort(key=lambda item: (item["_dist"], item["id"]))
        return [
            {
                "id": s["id"],
                "fact": s["fact"],
                "similarity": s["similarity"],
                "confidence": s["confidence"],
            }
            for s in scored[:top_k]
        ]

    def get_facts_missing_embeddings(
        self, user_id: str | None = None
    ) -> list[dict[str, object]]:
        """Return active facts lacking embeddings, optionally scoped to user_id."""
        rows = []
        for f in self.facts:
            if f["is_active"] and f["embedding"] is None and (user_id is None or f["user_id"] == user_id):
                rows.append({"id": f["id"], "user_id": f["user_id"], "fact": f["fact"]})
        return rows

    def update_fact_embedding(
        self, user_id: str, fact_id: int, embedding: list[float]
    ) -> bool:
        """Update the embedding vector for a fact belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        for f in self.facts:
            if f["id"] == fact_id and f["user_id"] == uid:
                f["embedding"] = list(embedding)
                return True
        return False

    def get_all_facts(self, user_id: str) -> list[str]:
        """Return all active facts belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [f["fact"] for f in self.facts if f["user_id"] == uid and f["is_active"]]

    def get_facts_with_ids(self, user_id: str) -> list[tuple[int, str]]:
        """Return (id, fact) tuples for active facts belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [(f["id"], f["fact"]) for f in self.facts if f["user_id"] == uid and f["is_active"]]

    def reinforce_fact(self, user_id: str, fact_id: int, boost: float = 0.1) -> float | None:
        """Increase confidence and reinforcement_count for a fact."""
        uid = memory_db._validate_user_id(user_id)
        for f in self.facts:
            if f["id"] == fact_id and f["user_id"] == uid:
                f["confidence"] = min(1.0, float(f["confidence"]) + max(0.0, float(boost)))
                f["reinforcement_count"] += 1
                f["is_active"] = True
                f["last_reinforced_at"] = datetime.now(timezone.utc)
                return float(f["confidence"])
        return None

    def decay_fact(
        self,
        user_id: str,
        fact_id: int,
        penalty: float = 0.3,
        archive_threshold: float = 0.15,
    ) -> dict[str, object] | None:
        """Decrease confidence for a fact and archive if below threshold."""
        uid = memory_db._validate_user_id(user_id)
        for f in self.facts:
            if f["id"] == fact_id and f["user_id"] == uid:
                f["confidence"] = max(0.0, float(f["confidence"]) - max(0.0, float(penalty)))
                if f["confidence"] < archive_threshold:
                    f["is_active"] = False
                return {
                    "id": f["id"],
                    "confidence": float(f["confidence"]),
                    "archived": not bool(f["is_active"]),
                }
        return None

    def delete_fact(self, user_id: str, fact_id: int) -> bool:
        """Delete fact_id only if it belongs to user_id."""
        uid = memory_db._validate_user_id(user_id)
        for i, f in enumerate(self.facts):
            if f["id"] == fact_id and f["user_id"] == uid:
                self.facts.pop(i)
                return True
        return False

    def clear_facts(self, user_id: str) -> int:
        """Delete all facts belonging to user_id and return count removed."""
        uid = memory_db._validate_user_id(user_id)
        before = len(self.facts)
        self.facts = [f for f in self.facts if f["user_id"] != uid]
        return before - len(self.facts)

    def get_extraction_watermark(self, user_id: str) -> int:
        """Return last processed message id for user_id."""
        uid = memory_db._validate_user_id(user_id)
        return self.watermarks.get(uid, 0)

    def set_extraction_watermark(self, user_id: str, last_message_id: int) -> None:
        """Update last processed message id monotonically."""
        uid = self.ensure_user(user_id)
        self.watermarks[uid] = max(self.watermarks.get(uid, 0), last_message_id)

    def get_messages_since(
        self, user_id: str, after_message_id: int, limit: int = 100
    ) -> list[dict[str, object]]:
        """Return messages for user_id with id > after_message_id."""
        uid = memory_db._validate_user_id(user_id)
        rows = [
            m
            for m in self.messages
            if m["user_id"] == uid and m["id"] > after_message_id
        ]
        return rows[:limit]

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
        """Record a synthetic pipeline_runs row."""
        self._run_seq += 1
        self.pipeline_runs.append(
            {
                "id": self._run_seq,
                "user_id": user_id,
                "started_at": started_at,
                "finished_at": finished_at,
                "rows_read": rows_read,
                "facts_written": facts_written,
                "facts_rejected": facts_rejected,
                "status": status,
                "error": error,
            }
        )
        return self._run_seq

    def get_pipeline_runs(
        self, user_id: str | None = None, limit: int = 20
    ) -> list[dict[str, object]]:
        """Return recorded pipeline_runs newest first."""
        rows = [
            r
            for r in self.pipeline_runs
            if user_id is None or r["user_id"] == user_id
        ]
        return list(reversed(rows))[:limit]

    def list_users(self) -> list[str]:
        """Return sorted list of known user_ids."""
        return sorted(self.users)

    def get_messages_for_user(
        self, user_id: str, limit: int = 50
    ) -> list[dict[str, object]]:
        """Return recent messages with metadata for user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [m for m in self.messages if m["user_id"] == uid][-limit:]

    def get_facts_detailed(
        self, user_id: str, include_inactive: bool = False
    ) -> list[dict[str, object]]:
        """Return detailed fact dictionaries for user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [
            {
                "id": f["id"],
                "user_id": f["user_id"],
                "fact": f["fact"],
                "source_message_id": f["source_message_id"],
                "confidence": f["confidence"],
                "reinforcement_count": f["reinforcement_count"],
                "is_active": f["is_active"],
                "has_embedding": f["embedding"] is not None,
                "created_at": f["created_at"],
                "last_reinforced_at": f["last_reinforced_at"],
            }
            for f in self.facts
            if f["user_id"] == uid and (include_inactive or f["is_active"])
        ]

    def save_goal(
        self,
        user_id: str,
        goal: str,
        priority: str = "medium",
        confidence: float = 1.0,
        source_message_id: int | None = None,
        embedding: list[float] | None = None,
    ) -> int | None:
        """Save an active goal unless blank or duplicate normalized goal."""
        uid = self.ensure_user(user_id)
        clean = goal.strip()
        if not clean:
            return None
        norm = memory_db.normalize_fact(clean)
        if any(
            g["user_id"] == uid and g["normalized_goal"] == norm for g in self.goals
        ):
            return None
        self._goal_seq += 1
        now = datetime.now(timezone.utc)
        self.goals.append(
            {
                "id": self._goal_seq,
                "user_id": uid,
                "goal": clean,
                "normalized_goal": norm,
                "status": "active",
                "priority": memory_db._normalize_priority(priority),
                "confidence": memory_db._clamp_confidence(confidence),
                "source_message_id": source_message_id,
                "embedding": list(embedding) if embedding is not None else None,
                "created_at": now,
                "updated_at": now,
                "completed_at": None,
            }
        )
        return self._goal_seq

    def get_goals(
        self, user_id: str, status: str | None = None
    ) -> list[dict[str, object]]:
        """Return goals for user_id, optionally filtered by status."""
        uid = memory_db._validate_user_id(user_id)
        valid_status = (
            memory_db._validate_goal_status(status) if status is not None else None
        )
        status_rank = {"active": 0, "paused": 1, "completed": 2}
        prio_rank = {"high": 0, "medium": 1, "low": 2}
        rows = [
            {
                "id": g["id"],
                "user_id": g["user_id"],
                "goal": g["goal"],
                "status": g["status"],
                "priority": g["priority"],
                "confidence": g["confidence"],
                "has_embedding": g["embedding"] is not None,
                "created_at": g["created_at"],
                "updated_at": g["updated_at"],
                "completed_at": g["completed_at"],
            }
            for g in self.goals
            if g["user_id"] == uid and (valid_status is None or g["status"] == valid_status)
        ]
        rows.sort(
            key=lambda r: (
                status_rank.get(str(r["status"]), 9),
                prio_rank.get(str(r["priority"]), 9),
                int(r["id"]),
            )
        )
        return rows

    def get_active_goals(self, user_id: str) -> list[dict[str, object]]:
        """Return only active goals for user_id."""
        return self.get_goals(user_id, status="active")

    def search_relevant_goals(
        self,
        user_id: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict[str, object]]:
        """Return top-k active goals ranked by semantic similarity and priority."""
        uid = memory_db._validate_user_id(user_id)
        if top_k <= 0:
            return []
        prio_bonus = {"high": 0.2, "medium": 0.1, "low": 0.0}
        scored = []
        for g in self.goals:
            if g["user_id"] != uid or g["status"] != "active":
                continue
            sim = (
                _cosine_similarity(query_embedding, g["embedding"])
                if g["embedding"] is not None
                else 0.5
            )
            score = 0.7 * sim + prio_bonus.get(g["priority"], 0.0)
            scored.append(
                {
                    "_score": score,
                    "id": g["id"],
                    "goal": g["goal"],
                    "priority": g["priority"],
                    "status": g["status"],
                    "similarity": sim,
                }
            )
        scored.sort(key=lambda r: (-r["_score"], r["id"]))
        return [
            {
                "id": s["id"],
                "goal": s["goal"],
                "priority": s["priority"],
                "status": s["status"],
                "similarity": s["similarity"],
            }
            for s in scored[:top_k]
        ]

    def update_goal_status(self, user_id: str, goal_id: int, status: str) -> bool:
        """Update goal status for user_id."""
        uid = memory_db._validate_user_id(user_id)
        valid_status = memory_db._validate_goal_status(status)
        for g in self.goals:
            if g["id"] == goal_id and g["user_id"] == uid:
                g["status"] = valid_status
                g["updated_at"] = datetime.now(timezone.utc)
                g["completed_at"] = (
                    datetime.now(timezone.utc) if valid_status == "completed" else None
                )
                return True
        return False

    def delete_goal(self, user_id: str, goal_id: int) -> bool:
        """Delete a goal belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        for i, g in enumerate(self.goals):
            if g["id"] == goal_id and g["user_id"] == uid:
                self.goals.pop(i)
                return True
        return False

    def clear_goals(self, user_id: str) -> int:
        """Delete all goals belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        before = len(self.goals)
        self.goals = [g for g in self.goals if g["user_id"] != uid]
        return before - len(self.goals)

    def ping(self) -> bool:
        """Return True for healthy in-memory store."""
        return True


@pytest.fixture()
def store(monkeypatch):
    """Install a fresh InMemoryStore as the module-level shared store."""
    fresh = InMemoryStore()
    monkeypatch.setattr(memory_db, "_store", fresh)
    return fresh


@pytest.fixture()
def fake_embeddings(monkeypatch):
    """Patch embeddings.embed_text and embed_texts with deterministic local vectors."""
    monkeypatch.setattr(embeddings, "embed_text", deterministic_embed)
    monkeypatch.setattr(
        embeddings,
        "embed_texts",
        lambda texts: [deterministic_embed(t) for t in texts],
    )
    return deterministic_embed


class FakeClient:
    """Stands in for the Groq client so tests never call the network."""

    def __init__(self, reply="", error=None):
        """Configure a canned reply or exception to raise."""
        self.reply, self.error, self.calls = reply, error, []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        """Record call parameters and return the fake completion response."""
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = type("M", (), {"content": self.reply})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


@pytest.fixture()
def fake_llm(monkeypatch):
    """Provide a helper to install a FakeClient on chat_engine."""
    import chat_engine

    def install(reply="", error=None):
        """Patch chat_engine.get_client to return a configured FakeClient."""
        client = FakeClient(reply, error)
        monkeypatch.setattr(chat_engine, "get_client", lambda: client)
        return client

    return install
