"""
main.py
Simple command-line interface to interact with the memory-enabled chatbot.

Run this file with --user <name>, talk to it, exit, run it again — it should
remember facts for that specific user without leaking facts across users.
"""

import argparse
import os
from dotenv import load_dotenv
import memory_db as db
import chat_engine as engine

load_dotenv()

TURN_COUNT_BEFORE_EXTRACTION = 3  # extract facts every N user turns


_COMMANDS_HELP = (
    "Commands: /facts   /forget <id>   /clear   /goals   /goal <text>   "
    "/done <id>   /reinforce <id>   /decay <id>   /search <query>"
)


def handle_command(user_id: str, command: str) -> None:
    """Handle memory, goal, confidence, and search CLI commands for user_id."""
    parts = command.strip().split()
    if not parts:
        print(_COMMANDS_HELP)
        return
    name = parts[0].lower()

    if name == "/facts":
        facts = db.get_facts_detailed(user_id)
        if not facts:
            print("\n(No facts stored yet)")
        for item in facts:
            conf = item.get("confidence", 1.0)
            print(f"  [{item['id']}] (conf={conf:.2f}) {item['fact']}")
    elif name == "/forget" and len(parts) == 2 and parts[1].isdigit():
        removed = db.delete_fact(user_id, int(parts[1]))
        print("Forgot it." if removed else "No fact with that id.")
    elif name == "/clear":
        print(f"Cleared {db.clear_facts(user_id)} facts.")
    elif name == "/goals":
        goals = engine.get_user_goals(user_id)
        if not goals:
            print("\n(No goals stored yet)")
        for g in goals:
            print(f"  [{g['id']}] ({g['status']}, {g['priority']}) {g['goal']}")
    elif name == "/goal" and len(parts) >= 2:
        goal_text = command.strip()[len(parts[0]):].strip()
        gid = engine.add_user_goal(user_id, goal_text)
        print(
            f"Added goal [{gid}]: {goal_text}"
            if gid is not None
            else "Goal was blank or already exists."
        )
    elif name == "/done" and len(parts) == 2 and parts[1].isdigit():
        ok = engine.update_user_goal_status(user_id, int(parts[1]), "completed")
        print("Marked goal completed." if ok else "No goal with that id.")
    elif name == "/reinforce" and len(parts) == 2 and parts[1].isdigit():
        new_conf = engine.reinforce_user_fact(user_id, int(parts[1]))
        print(
            f"Reinforced fact {parts[1]} -> confidence={new_conf:.2f}"
            if new_conf is not None
            else "No fact with that id."
        )
    elif name == "/decay" and len(parts) == 2 and parts[1].isdigit():
        res = engine.decay_user_fact(user_id, int(parts[1]))
        if res is not None:
            state = "archived" if res["archived"] else f"confidence={res['confidence']:.2f}"
            print(f"Decayed fact {parts[1]} -> {state}")
        else:
            print("No fact with that id.")
    elif name == "/search" and len(parts) >= 2:
        query = command.strip()[len(parts[0]):].strip()
        matches = engine.retrieve_relevant_facts(user_id, query, top_k=5)
        if not matches:
            print("\n(No matching facts)")
        for m in matches:
            print(f"  [{m['id']}] (sim={m['similarity']:.3f}) {m['fact']}")
    else:
        print(_COMMANDS_HELP)


def resolve_user_id(cli_user: str | None) -> str:
    """Resolve user_id from CLI flag or interactive prompt, defaulting to 'default'."""
    if cli_user and cli_user.strip():
        return cli_user.strip()
    entered = input("User ID (press Enter for 'default'): ").strip()
    return entered or "default"


def main() -> None:
    """Run the per-user chat loop: talk, extract facts every few turns, save on exit."""
    parser = argparse.ArgumentParser(description="AI Personalized Memory Layer CLI")
    parser.add_argument("--user", help="User ID to isolate conversation and facts")
    args = parser.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY is not set. In PowerShell run:")
        print('  $env:GROQ_API_KEY="your-key"')
        return

    if not os.environ.get("DATABASE_URL"):
        print("DATABASE_URL is not set. In PowerShell run:")
        print('  $env:DATABASE_URL="postgresql://user:pass@host/db?sslmode=require"')
        return

    user_id = resolve_user_id(args.user)
    db.init_db()
    db.ensure_user(user_id)

    print("=" * 50)
    print(f"AI Memory Layer (user: {user_id}) — type 'exit' to quit")
    print(_COMMANDS_HELP)
    print("=" * 50)

    existing_facts = db.get_all_facts(user_id)
    if existing_facts:
        print(f"\n(Loaded {len(existing_facts)} known facts for {user_id})\n")

    turn_count = 0

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = "exit"

        if user_input.lower() in ("exit", "quit"):
            print("\nSaving memory before exit...")
            engine.extract_facts_from_conversation(user_id)
            print("Goodbye!")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            handle_command(user_id, user_input)
            continue

        reply = engine.get_response(user_id, user_input)
        print(f"\nAssistant: {reply}")

        turn_count += 1
        if turn_count % TURN_COUNT_BEFORE_EXTRACTION == 0:
            engine.extract_facts_from_conversation(user_id)


if __name__ == "__main__":
    main()