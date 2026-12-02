"""Shared pytest fixtures for testing chat_engine, CLI, and memory_db."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memory_db  # noqa: E402


class InMemoryStore:
    """In-memory stand-in for MemoryStore so engine and CLI tests need no DB."""

    def __init__(self):
        """Initialize empty per-user storage structures."""
        self.users: set[str] = set()
        self.messages: list[dict] = []
        self.facts: list[dict] = []
        self._msg_seq = 0
        self._fact_seq = 0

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
            {"id": self._msg_seq, "user_id": uid, "role": role, "content": content}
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
    ) -> bool:
        """Save a fact for user_id unless blank or normalized duplicate."""
        uid = self.ensure_user(user_id)
        clean = fact.strip()
        if not clean:
            return False
        norm = memory_db.normalize_fact(clean)
        if any(
            f["user_id"] == uid and f["normalized_fact"] == norm for f in self.facts
        ):
            return False
        self._fact_seq += 1
        self.facts.append(
            {
                "id": self._fact_seq,
                "user_id": uid,
                "fact": clean,
                "normalized_fact": norm,
                "source_message_id": source_message_id,
                "confidence": confidence,
            }
        )
        return True

    def get_all_facts(self, user_id: str) -> list[str]:
        """Return all facts belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [f["fact"] for f in self.facts if f["user_id"] == uid]

    def get_facts_with_ids(self, user_id: str) -> list[tuple[int, str]]:
        """Return (id, fact) tuples belonging to user_id."""
        uid = memory_db._validate_user_id(user_id)
        return [(f["id"], f["fact"]) for f in self.facts if f["user_id"] == uid]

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


@pytest.fixture()
def store(monkeypatch):
    """Install a fresh InMemoryStore as the module-level shared store."""
    fresh = InMemoryStore()
    monkeypatch.setattr(memory_db, "_store", fresh)
    return fresh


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
