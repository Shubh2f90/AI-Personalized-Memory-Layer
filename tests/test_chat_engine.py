"""Tests for chat_engine semantic retrieval, prompt construction, replies, and extraction."""

import json
import chat_engine
import memory_db as db


def test_system_prompt_without_facts_is_plain(store, fake_embeddings):
    """Users with no facts receive the default system prompt."""
    assert chat_engine.build_system_prompt("alice", "hello") == "You are a helpful assistant."


def test_system_prompt_retrieves_top_k_relevant_facts_for_user(store, fake_embeddings):
    """build_system_prompt injects only the top-k semantically relevant facts for target user."""
    db.save_fact("alice", "is learning SQL", embedding=fake_embeddings("is learning SQL"))
    db.save_fact("alice", "prefers dark mode", embedding=fake_embeddings("prefers dark mode"))
    db.save_fact("bob", "is a SQL DBA", embedding=fake_embeddings("is a SQL DBA"))

    prompt = chat_engine.build_system_prompt("alice", "Help me write a SQL query", top_k=1)

    assert "- is learning SQL" in prompt
    assert "prefers dark mode" not in prompt
    assert "SQL DBA" not in prompt


def test_fact_from_50_messages_ago_is_retrieved_for_related_question(
    store, fake_embeddings, fake_llm
):
    """A fact stored 50+ messages ago (outside recent history) is retrieved by similarity."""
    db.save_fact(
        "alice",
        "User is severely allergic to peanuts",
        embedding=fake_embeddings("User is severely allergic to peanuts"),
    )
    db.save_fact(
        "alice",
        "User prefers dark mode in editors",
        embedding=fake_embeddings("User prefers dark mode in editors"),
    )

    for i in range(55):
        db.save_message("alice", "user" if i % 2 == 0 else "assistant", f"Unrelated chat turn {i}")

    client = fake_llm(reply="Avoid anything with peanuts.")
    reply = chat_engine.get_response(
        "alice", "What snacks should I avoid for my peanut allergy?", top_k=1
    )

    assert reply == "Avoid anything with peanuts."
    sent_system = client.calls[0]["messages"][0]["content"]
    assert "allergic to peanuts" in sent_system
    assert "dark mode" not in sent_system
    assert len(client.calls[0]["messages"]) == 11


def test_successful_reply_saves_both_messages_for_user(store, fake_embeddings, fake_llm):
    """A valid LLM reply persists both user and assistant messages under user_id."""
    fake_llm(reply="Hello there")

    reply = chat_engine.get_response("alice", "Hi")

    assert reply == "Hello there"
    assert [m["role"] for m in db.get_recent_messages("alice")] == ["user", "assistant"]
    assert db.get_recent_messages("bob") == []


def test_llm_error_saves_nothing(store, fake_embeddings, fake_llm):
    """An LLM exception returns an error string and saves no messages."""
    fake_llm(error=RuntimeError("network down"))

    reply = chat_engine.get_response("alice", "Hi")

    assert reply.startswith("[Error talking to the model")
    assert db.get_recent_messages("alice") == []


def test_empty_reply_saves_nothing(store, fake_embeddings, fake_llm):
    """An empty/whitespace LLM reply is rejected and saves no messages."""
    fake_llm(reply="   ")

    assert "empty reply" in chat_engine.get_response("alice", "Hi")
    assert db.get_recent_messages("alice") == []


def test_new_user_message_is_sent_to_the_model(store, fake_embeddings, fake_llm):
    """The model receives system prompt + user's recent history + new message."""
    client = fake_llm(reply="ok")

    chat_engine.get_response("alice", "What is SQL?")

    sent = client.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[-1] == {"role": "user", "content": "What is SQL?"}
    assert client.calls[0]["reasoning_effort"] == "low"
    assert client.calls[0]["max_tokens"] >= 1000


def test_extraction_stores_new_facts_with_embeddings_and_skips_duplicates(
    store, fake_embeddings, fake_llm
):
    """extract_facts_from_conversation delegates to incremental JSON extractor."""
    msg_id = db.save_message("alice", "user", "I like short answers and am learning pandas")
    db.save_message("alice", "assistant", "Noted")
    db.save_fact("alice", "likes short answers", embedding=fake_embeddings("likes short answers"))
    fake_llm(
        reply=json.dumps(
            {
                "facts": [
                    {"fact": "Likes Short Answers", "confidence": 0.9, "source_message_id": msg_id},
                    {"fact": "is learning pandas", "confidence": 0.95, "source_message_id": msg_id},
                ]
            }
        )
    )

    summary = chat_engine.extract_facts_from_conversation("alice")

    assert summary["status"] == "success"
    assert summary["facts_written"] == 1
    assert summary["facts_rejected"] == 1
    assert db.get_all_facts("alice") == ["likes short answers", "is learning pandas"]
    assert db.get_all_facts("bob") == []
    assert store.get_facts_missing_embeddings("alice") == []


def test_extraction_empty_facts_list_stores_nothing(store, fake_embeddings, fake_llm):
    """Empty facts JSON array stores nothing and advances watermark."""
    db.save_message("alice", "user", "hi")
    db.save_message("alice", "assistant", "hello")
    fake_llm(reply='{"facts": []}')

    summary = chat_engine.extract_facts_from_conversation("alice")

    assert summary["status"] == "success"
    assert summary["facts_written"] == 0
    assert db.get_all_facts("alice") == []


def test_system_prompt_injects_active_goals_alongside_facts(store, fake_embeddings):
    """build_system_prompt_with_facts includes active goals for target user only."""
    db.save_fact("alice", "is learning SQL", embedding=fake_embeddings("is learning SQL"))
    db.save_goal(
        "alice",
        "Build a SQL analytics pipeline",
        priority="high",
        embedding=fake_embeddings("Build a SQL analytics pipeline"),
    )
    db.save_goal("bob", "Learn mobile dev", priority="high")

    prompt = chat_engine.build_system_prompt("alice", "Help with my SQL pipeline")

    assert "- is learning SQL" in prompt
    assert "Active goals:" in prompt
    assert "- [high] Build a SQL analytics pipeline" in prompt
    assert "Learn mobile dev" not in prompt
