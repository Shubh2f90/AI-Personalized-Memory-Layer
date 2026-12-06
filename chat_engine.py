"""
chat_engine.py
Handles talking to the LLM and the core "memory injection" logic.

Flow for every message:
1. Embed the user's current message and retrieve top-k relevant facts via cosine similarity
2. Pull recent conversation turns for short-term continuity
3. Build a system prompt that includes only those relevant facts as context
4. Send everything to the LLM
5. Save both the user's message and the assistant's reply
6. Every few turns, ask the LLM to extract new durable facts and embed them
"""

import os
from dotenv import load_dotenv
from groq import Groq
import embeddings
import memory_db as db

load_dotenv()

MODEL = "openai/gpt-oss-20b"
DEFAULT_TOP_K = 5

_client = None


def get_client():
    """Create the Groq client on first use. Reads GROQ_API_KEY from the
    environment (never hardcoded) and fails with a clear message if missing."""
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                'GROQ_API_KEY is not set. In PowerShell run: '
                '$env:GROQ_API_KEY="your-key"'
            )
        _client = Groq(api_key=api_key)
    return _client


def retrieve_relevant_facts(
    user_id: str,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, object]]:
    """Embed query and fetch the top-k most similar facts for user_id."""
    clean_query = (query or "").strip()
    if not clean_query or top_k <= 0:
        return []
    query_vec = embeddings.embed_text(clean_query)
    return db.search_relevant_facts(user_id, query_vec, top_k=top_k)


def build_system_prompt_with_facts(
    user_id: str,
    user_message: str = "",
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[dict[str, object]]]:
    """Build the system prompt from top-k semantically relevant facts and return both."""
    relevant = retrieve_relevant_facts(user_id, user_message, top_k=top_k)

    if not relevant:
        return "You are a helpful assistant.", []

    facts_text = "\n".join(f"- {item['fact']}" for item in relevant)
    prompt = (
        "You are a helpful assistant with memory of this user from past "
        "conversations. Use the following known facts naturally, without "
        "explicitly mentioning that you're using stored memory:\n\n"
        f"{facts_text}"
    )
    return prompt, relevant


def build_system_prompt(
    user_id: str,
    user_message: str = "",
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Construct a system prompt containing the top-k relevant facts for user_message."""
    prompt, _ = build_system_prompt_with_facts(
        user_id, user_message=user_message, top_k=top_k
    )
    return prompt


def get_response(
    user_id: str,
    user_message: str,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Send user_id's message to the LLM with top-k relevant facts and recent history.

    Uses reasoning_effort="low" and a larger max_tokens because gpt-oss-20b is
    a reasoning model: with a small budget it can spend every token thinking
    and return an empty string. Error and empty replies are shown to the user
    but nothing is saved for them (neither the reply nor the user message),
    so they can't pollute future context.
    """
    system_prompt = build_system_prompt(
        user_id, user_message=user_message, top_k=top_k
    )
    history = db.get_recent_messages(user_id, limit=9) + [
        {"role": "user", "content": user_message}
    ]

    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": system_prompt}] + history,
            max_tokens=2000,
            reasoning_effort="low",
        )
        reply = (response.choices[0].message.content or "").strip()
    except Exception as e:
        return f"[Error talking to the model: {e}]"

    if not reply:
        return "[The model returned an empty reply. Please try again.]"

    # Save the pair only after a good reply, so a failed call never leaves a
    # dangling user message that would confuse future context.
    db.save_message(user_id, "user", user_message)
    db.save_message(user_id, "assistant", reply)
    return reply


def extract_facts_from_conversation(user_id: str) -> None:
    """Ask the LLM to look at recent conversation for user_id and extract new
    durable facts, embedding each stored fact for semantic retrieval.
    """
    history = db.get_recent_messages(user_id, 10)
    if len(history) < 2:
        return  # not enough conversation yet

    conversation_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in history
    )

    existing_facts = db.get_all_facts(user_id)
    existing_text = "\n".join(existing_facts) if existing_facts else "None yet."

    extraction_prompt = f"""Here is a recent conversation:

{conversation_text}

Here are facts already known about the user:
{existing_text}

Extract ONLY new, durable facts about the user worth remembering long-term
(preferences, goals, skill level, ongoing projects, communication style).
Do NOT repeat facts already known. Do NOT include one-off details that
don't matter later.

Reply with each new fact on its own line. If there are no new facts worth
storing, reply with exactly: NONE
"""

    try:
        response = get_client().chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": extraction_prompt}],
            max_tokens=1000,
            reasoning_effort="low",
        )
        result = (response.choices[0].message.content or "").strip()
    except Exception as e:
        print(f"[Fact extraction failed: {e}]")
        return

    if not result or result.upper() == "NONE":
        return

    known = {db.normalize_fact(f) for f in existing_facts}
    new_facts = [
        line.lstrip("-*• ").strip() for line in result.split("\n") if line.strip()
    ]
    for fact in new_facts:
        norm = db.normalize_fact(fact)
        if norm and norm not in known:
            fact_vec = embeddings.embed_text(fact)
            db.save_fact(user_id, fact, embedding=fact_vec)
            known.add(norm)