"""Shared fixtures. Every test gets a throwaway SQLite file."""

import os
import sys
from pathlib import Path

import pytest

# Point the module-level store at a temp file before the app modules import.
os.environ.setdefault("MEMORY_DB_PATH", str(Path(__file__).parent / "_import_time.db"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memory_db  # noqa: E402


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """A fresh MemoryStore, also installed as the module-level shared store."""
    fresh = memory_db.MemoryStore(tmp_path / "test.db")
    monkeypatch.setattr(memory_db, "_store", fresh)
    return fresh


class FakeClient:
    """Stands in for the Groq client so tests never call the network."""

    def __init__(self, reply="", error=None):
        self.reply, self.error, self.calls = reply, error, []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        message = type("M", (), {"content": self.reply})()
        return type("R", (), {"choices": [type("C", (), {"message": message})()]})()


@pytest.fixture()
def fake_llm(monkeypatch):
    import chat_engine

    def install(reply="", error=None):
        client = FakeClient(reply, error)
        monkeypatch.setattr(chat_engine, "get_client", lambda: client)
        return client

    return install
