"""Tests for CLI memory commands scoped by user_id."""

import main
import memory_db as db


def test_facts_command_lists_only_target_user_ids(store, capsys):
    """/facts lists facts for the active user without leaking other users."""
    db.save_fact("alice", "likes tea")
    db.save_fact("bob", "likes coffee")

    main.handle_command("alice", "/facts")

    out = capsys.readouterr().out
    assert "likes tea" in out
    assert "likes coffee" not in out


def test_forget_command_deletes_by_id_for_user(store, capsys):
    """/forget removes only the active user's fact by id."""
    db.save_fact("alice", "likes tea")
    db.save_fact("bob", "likes coffee")
    alice_id = db.get_facts_with_ids("alice")[0][0]
    bob_id = db.get_facts_with_ids("bob")[0][0]

    main.handle_command("alice", f"/forget {bob_id}")
    assert "No fact with that id" in capsys.readouterr().out
    assert db.get_all_facts("bob") == ["likes coffee"]

    main.handle_command("alice", f"/forget {alice_id}")
    assert db.get_all_facts("alice") == []
    assert "Forgot it" in capsys.readouterr().out


def test_clear_command_removes_only_target_user(store, capsys):
    """/clear deletes only the active user's facts."""
    db.save_fact("alice", "a")
    db.save_fact("alice", "b")
    db.save_fact("bob", "c")

    main.handle_command("alice", "/clear")

    assert db.get_all_facts("alice") == []
    assert db.get_all_facts("bob") == ["c"]
    assert "Cleared 2 facts" in capsys.readouterr().out


def test_unknown_command_prints_help(store, capsys):
    """Unknown slash commands print available commands."""
    main.handle_command("alice", "/nope")

    assert "Commands:" in capsys.readouterr().out


def test_goal_confidence_and_search_cli_commands(store, fake_embeddings, capsys):
    """/goal, /goals, /done, /reinforce, /decay, and /search work per user."""
    main.handle_command("alice", "/goal Learn pgvector")
    assert "Added goal" in capsys.readouterr().out

    main.handle_command("alice", "/goals")
    assert "Learn pgvector" in capsys.readouterr().out

    gid = db.get_goals("alice")[0]["id"]
    main.handle_command("alice", f"/done {gid}")
    assert "Marked goal completed" in capsys.readouterr().out
    assert db.get_active_goals("alice") == []

    db.save_fact(
        "alice",
        "Uses PostgreSQL",
        confidence=0.5,
        embedding=fake_embeddings("Uses PostgreSQL"),
    )
    fid = db.get_facts_with_ids("alice")[0][0]

    main.handle_command("alice", f"/reinforce {fid}")
    assert "confidence=0.60" in capsys.readouterr().out

    main.handle_command("alice", "/search postgres")
    assert "Uses PostgreSQL" in capsys.readouterr().out

    main.handle_command("alice", f"/decay {fid}")
    assert "confidence=0.30" in capsys.readouterr().out
