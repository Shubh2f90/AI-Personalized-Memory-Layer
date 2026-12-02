import main
import memory_db as db


def test_facts_command_lists_ids(store, capsys):
    db.save_fact("likes tea")

    main.handle_command("/facts")

    assert "likes tea" in capsys.readouterr().out


def test_forget_command_deletes_by_id(store, capsys):
    db.save_fact("likes tea")
    fact_id = db.get_facts_with_ids()[0][0]

    main.handle_command(f"/forget {fact_id}")

    assert db.get_all_facts() == []
    assert "Forgot it" in capsys.readouterr().out


def test_clear_command_removes_everything(store, capsys):
    db.save_fact("a")
    db.save_fact("b")

    main.handle_command("/clear")

    assert db.get_all_facts() == []
    assert "Cleared 2 facts" in capsys.readouterr().out


def test_unknown_command_prints_help(store, capsys):
    main.handle_command("/nope")

    assert "Commands:" in capsys.readouterr().out
