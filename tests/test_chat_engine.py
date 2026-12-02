"""Tests for chat_engine per-user prompt construction, replies, and fact extraction."""

import chat_engine
import memory_db as db


def test_system_prompt_without_facts_is_plain(store):
    """Users with no facts receive the default system prompt."""
    assert chat_engine.build_system_prompt("alice") == "You are a helpful assistant."


def test_system_prompt_includes_only_target_user_facts(store):
    """build_system_prompt injects only the requested user's facts."""
    db.save_fact("alice", "is a data engineering intern")
    db.save_fact("bob", "is a mobile developer")

    prompt = chat_engine.build_system_prompt("alice")

    assert "- is a data engineering intern" in prompt
    assert "mobile developer" not in prompt


def test_successful_reply_saves_both_messages_for_user(store, fake_llm):
    """A valid LLM reply persists both user and assistant messages under user_id."""
    fake_llm(reply="Hello there")

    reply = chat_engine.get_response("alice", "Hi")

    assert reply == "Hello there"
    assert [m["role"] for m in db.get_recent_messages("alice")] == ["user", "assistant"]
    assert db.get_recent_messages("bob") == []


def test_llm_error_saves_nothing(store, fake_llm):
    """An LLM exception returns an error string and saves no messages."""
    fake_llm(error=RuntimeError("network down"))

    reply = chat_engine.get_response("alice", "Hi")

    assert reply.startswith("[Error talking to the model")
    assert db.get_recent_messages("alice") == []


def test_empty_reply_saves_nothing(store, fake_llm):
    """An empty/whitespace LLM reply is rejected and saves no messages."""
    fake_llm(reply="   ")

    assert "empty reply" in chat_engine.get_response("alice", "Hi")
    assert db.get_recent_messages("alice") == []


def test_new_user_message_is_sent_to_the_model(store, fake_llm):
    """The model receives system prompt + user's recent history + new message."""
    client = fake_llm(reply="ok")

    chat_engine.get_response("alice", "What is SQL?")

    sent = client.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[-1] == {"role": "user", "content": "What is SQL?"}
    assert client.calls[0]["reasoning_effort"] == "low"
    assert client.calls[0]["max_tokens"] >= 1000


def test_extraction_stores_new_facts_and_skips_duplicates(store, fake_llm):
    """extract_facts_from_conversation deduplicates normalized facts per user."""
    db.save_message("alice", "user", "I like short answers")
    db.save_message("alice", "assistant", "Noted")
    db.save_fact("alice", "likes short answers")
    fake_llm(reply="- Likes Short Answers\n- is learning pandas\n")

    chat_engine.extract_facts_from_conversation("alice")

    assert db.get_all_facts("alice") == ["likes short answers", "is learning pandas"]
    assert db.get_all_facts("bob") == []


def test_extraction_none_stores_nothing(store, fake_llm):
    """NONE response from extraction stores no facts."""
    db.save_message("alice", "user", "hi")
    db.save_message("alice", "assistant", "hello")
    fake_llm(reply="NONE")

    chat_engine.extract_facts_from_conversation("alice")

    assert db.get_all_facts("alice") == []
