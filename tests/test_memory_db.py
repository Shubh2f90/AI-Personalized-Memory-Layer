def test_messages_come_back_oldest_first_and_respect_limit(store):
    for i in range(5):
        store.save_message("user", f"msg {i}")

    recent = store.get_recent_messages(limit=3)

    assert [m["content"] for m in recent] == ["msg 2", "msg 3", "msg 4"]


def test_facts_are_stored_in_order(store):
    store.save_fact("prefers short answers")
    store.save_fact("learning SQL")

    assert store.get_all_facts() == ["prefers short answers", "learning SQL"]


def test_delete_fact_removes_only_that_fact(store):
    store.save_fact("a")
    store.save_fact("b")
    first_id = store.get_facts_with_ids()[0][0]

    assert store.delete_fact(first_id) is True
    assert store.get_all_facts() == ["b"]
    assert store.delete_fact(9999) is False


def test_clear_facts_returns_count(store):
    store.save_fact("a")
    store.save_fact("b")

    assert store.clear_facts() == 2
    assert store.get_all_facts() == []
