import chat_engine
import memory_db as db


def test_system_prompt_without_facts_is_plain(store):
    assert chat_engine.build_system_prompt() == "You are a helpful assistant."


def test_system_prompt_includes_stored_facts(store):
    db.save_fact("is a data engineering intern")

    prompt = chat_engine.build_system_prompt()

    assert "- is a data engineering intern" in prompt


def test_successful_reply_saves_both_messages(store, fake_llm):
    fake_llm(reply="Hello there")

    reply = chat_engine.get_response("Hi")

    assert reply == "Hello there"
    assert [m["role"] for m in db.get_recent_messages()] == ["user", "assistant"]


def test_llm_error_saves_nothing(store, fake_llm):
    fake_llm(error=RuntimeError("network down"))

    reply = chat_engine.get_response("Hi")

    assert reply.startswith("[Error talking to the model")
    assert db.get_recent_messages() == []


def test_empty_reply_saves_nothing(store, fake_llm):
    fake_llm(reply="   ")

    assert "empty reply" in chat_engine.get_response("Hi")
    assert db.get_recent_messages() == []


def test_new_user_message_is_sent_to_the_model(store, fake_llm):
    client = fake_llm(reply="ok")

    chat_engine.get_response("What is SQL?")

    sent = client.calls[0]["messages"]
    assert sent[0]["role"] == "system"
    assert sent[-1] == {"role": "user", "content": "What is SQL?"}


def test_extraction_stores_new_facts_and_skips_duplicates(store, fake_llm):
    db.save_message("user", "I like short answers")
    db.save_message("assistant", "Noted")
    db.save_fact("likes short answers")
    fake_llm(reply="- Likes Short Answers\n- is learning pandas\n")

    chat_engine.extract_facts_from_conversation()

    assert db.get_all_facts() == ["likes short answers", "is learning pandas"]


def test_extraction_none_stores_nothing(store, fake_llm):
    db.save_message("user", "hi")
    db.save_message("assistant", "hello")
    fake_llm(reply="NONE")

    chat_engine.extract_facts_from_conversation()

    assert db.get_all_facts() == []
