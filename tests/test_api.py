"""Tests for FastAPI REST endpoints, Pydantic validation, user isolation, and Swagger docs."""

import json
from fastapi.testclient import TestClient

import api
import memory_db as db


def test_health_endpoint_ok(store):
    """GET /health returns 200 and connected status when DB ping succeeds."""
    with TestClient(api.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "database": "connected"}


def test_health_endpoint_returns_503_when_db_fails(store, monkeypatch):
    """GET /health returns 503 if database connectivity fails."""
    monkeypatch.setattr(store, "ping", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    with TestClient(api.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 503


def test_swagger_docs_and_openapi_routes_available(store):
    """Swagger UI (/docs) and OpenAPI schema expose all expected routes."""
    with TestClient(api.app) as client:
        docs_resp = client.get("/docs")
        schema_resp = client.get("/openapi.json")

    assert docs_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    assert "/health" in paths
    assert "/chat" in paths
    assert "/memory/{user_id}" in paths
    assert "get" in paths["/memory/{user_id}"]
    assert "delete" in paths["/memory/{user_id}"]


def test_chat_memory_and_delete_roundtrip_with_user_isolation(
    store, fake_embeddings, monkeypatch
):
    """POST /chat, GET /memory/{user_id}, and DELETE /memory/{user_id} isolate users cleanly."""
    db.save_fact(
        "alice", "Prefers concise SQL examples", embedding=fake_embeddings("Prefers concise SQL examples")
    )
    db.save_fact("bob", "Uses Java", embedding=fake_embeddings("Uses Java"))

    replies = [
        "Use SELECT DISTINCT.",
        json.dumps({"facts": [{"fact": "Working with Postgres", "confidence": 0.9}]}),
    ]

    class SeqClient:
        """Return sequential replies for chat followed by extraction."""

        def __init__(self):
            """Configure chat.completions interface."""
            self.chat = self
            self.completions = self

        def create(self, **_kwargs):
            """Pop next canned reply."""
            text = replies.pop(0)
            msg = type("M", (), {"content": text})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()]})()

    import chat_engine

    seq_client = SeqClient()
    monkeypatch.setattr(chat_engine, "get_client", lambda: seq_client)

    with TestClient(api.app) as client:
        chat_resp = client.post(
            "/chat",
            json={
                "user_id": "alice",
                "message": "Show me a SQL query",
                "top_k": 1,
                "extract_facts": True,
            },
        )
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert body["reply"] == "Use SELECT DISTINCT."
        assert body["saved"] is True
        assert len(body["retrieved_facts"]) == 1
        assert body["retrieved_facts"][0]["fact"] == "Prefers concise SQL examples"
        assert body["extraction_run"]["facts_written"] == 1

        alice_mem = client.get("/memory/alice")
        assert alice_mem.status_code == 200
        assert alice_mem.json()["count"] == 2
        assert alice_mem.json()["watermark_message_id"] > 0

        bob_mem = client.get("/memory/bob")
        assert bob_mem.json()["count"] == 1
        assert bob_mem.json()["facts"][0]["fact"] == "Uses Java"

        del_resp = client.delete("/memory/alice")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"user_id": "alice", "deleted_count": 2}
        assert client.get("/memory/alice").json()["count"] == 0
        assert client.get("/memory/bob").json()["count"] == 1


def test_chat_rejects_blank_user_or_message(store):
    """Pydantic rejects empty/whitespace user_id or message with 422."""
    with TestClient(api.app) as client:
        resp = client.post("/chat", json={"user_id": "   ", "message": "hello"})
    assert resp.status_code == 422


def test_api_confidence_and_goal_endpoints(store, fake_embeddings):
    """API supports fact reinforce/decay/delete and full goal CRUD with user isolation."""
    db.save_fact(
        "alice",
        "Uses FastAPI",
        confidence=0.5,
        embedding=fake_embeddings("Uses FastAPI"),
    )
    fid = db.get_facts_with_ids("alice")[0][0]

    with TestClient(api.app) as client:
        assert "/goals/{user_id}" in client.get("/openapi.json").json()["paths"]

        reinf = client.post(f"/memory/alice/facts/{fid}/reinforce", json={"amount": 0.2})
        assert reinf.status_code == 200
        assert reinf.json()["confidence"] == 0.7

        decayed = client.post(f"/memory/alice/facts/{fid}/decay", json={"amount": 0.6})
        assert decayed.status_code == 200
        assert decayed.json()["archived"] is True

        # Bob cannot reinforce or delete Alice's fact
        assert client.post(f"/memory/bob/facts/{fid}/reinforce").status_code == 404
        assert client.delete(f"/memory/bob/facts/{fid}").status_code == 404
        assert client.delete(f"/memory/alice/facts/{fid}").status_code == 200

        g_res = client.post(
            "/goals/alice", json={"goal": "Finish Phase 4", "priority": "high"}
        )
        assert g_res.status_code == 201
        gid = g_res.json()["goal_id"]

        listed = client.get("/goals/alice", params={"goal_status": "active"}).json()
        assert len(listed["goals"]) == 1

        patched = client.patch(f"/goals/alice/{gid}", json={"status": "completed"})
        assert patched.status_code == 200
        assert patched.json()["status"] == "completed"

        assert client.delete(f"/goals/bob/{gid}").status_code == 404
        assert client.delete(f"/goals/alice/{gid}").status_code == 200
