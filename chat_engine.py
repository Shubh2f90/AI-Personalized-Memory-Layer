"""
chat_engine.py
Handles talking to the LLM and the core "memory injection" logic.

Flow for every message:
1. Embed the user's current message and retrieve top-k relevant facts via cosine similarity
2. Pull recent conversation turns for short-term continuity
3. Build a system prompt that includes only those relevant facts as context
4. Send everything to the LLM
5. Save both the user's message and the assistant's reply
6. Delegate incremental, watermarked fact extraction to fact_extractor.py
"""

import os
from dotenv import load_dotenv
from groq import Groq
import embeddings
import fact_extractor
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


def initialize_storage() -> None:
    """Initialize database schema idempotently via memory_db."""
    db.init_db()


def check_health() -> bool:
    """Verify database connectivity for health checks."""
    return db.ping()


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


def retrieve_relevant_goals(
    user_id: str,
    query: str = "",
    top_k: int = 3,
) -> list[dict[str, object]]:
    """Fetch top-k active goals for user_id, ranked semantically when query is non-empty."""
    if top_k <= 0:
        return []
    clean_query = (query or "").strip()
    if clean_query:
        query_vec = embeddings.embed_text(clean_query)
        return db.search_relevant_goals(user_id, query_vec, top_k=top_k)
    return db.get_active_goals(user_id)[:top_k]


def build_system_prompt_with_facts(
    user_id: str,
    user_message: str = "",
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[dict[str, object]]]:
    """Build the system prompt from top-k semantically relevant facts & active goals."""
    relevant = retrieve_relevant_facts(user_id, user_message, top_k=top_k)
    goals = retrieve_relevant_goals(user_id, user_message, top_k=3)

    if not relevant and not goals:
        return "You are a helpful assistant.", []

    sections = [
        "You are a helpful assistant with memory of this user from past "
        "conversations. Use the following known context naturally, without "
        "explicitly mentioning that you're using stored memory:"
    ]
    if relevant:
        facts_text = "\n".join(f"- {item['fact']}" for item in relevant)
        sections.append(facts_text)
    if goals:
        goals_text = "\n".join(
            f"- [{g.get('priority', 'medium')}] {g['goal']}" for g in goals
        )
        sections.append(f"Active goals:\n{goals_text}")

    return "\n\n".join(sections), relevant


def build_system_prompt(
    user_id: str,
    user_message: str = "",
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Construct a system prompt containing the top-k relevant facts and active goals."""
    prompt, _ = build_system_prompt_with_facts(
        user_id, user_message=user_message, top_k=top_k
    )
    return prompt


def chat_turn(
    user_id: str,
    user_message: str,
    top_k: int = DEFAULT_TOP_K,
    run_extraction: bool = False,
) -> dict[str, object]:
    """Process one chat turn and return reply, retrieved facts/goals, and optional pipeline run.

    Uses reasoning_effort="low" and a larger max_tokens because gpt-oss-20b is
    a reasoning model: with a small budget it can spend every token thinking
    and return an empty string. Error and empty replies are returned to the
    caller without saving anything to the database.
    """
    system_prompt, retrieved_facts = build_system_prompt_with_facts(
        user_id, user_message=user_message, top_k=top_k
    )
    retrieved_goals = retrieve_relevant_goals(user_id, user_message, top_k=3)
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
        return {
            "reply": f"[Error talking to the model: {e}]",
            "retrieved_facts": retrieved_facts,
            "retrieved_goals": retrieved_goals,
            "saved": False,
            "extraction_run": None,
        }

    if not reply:
        return {
            "reply": "[The model returned an empty reply. Please try again.]",
            "retrieved_facts": retrieved_facts,
            "retrieved_goals": retrieved_goals,
            "saved": False,
            "extraction_run": None,
        }

    # Save the pair only after a good reply, so a failed call never leaves a
    # dangling user message that would confuse future context.
    db.save_message(user_id, "user", user_message)
    db.save_message(user_id, "assistant", reply)

    extraction_run = None
    if run_extraction:
        extraction_run = extract_facts_from_conversation(user_id)

    return {
        "reply": reply,
        "retrieved_facts": retrieved_facts,
        "retrieved_goals": retrieved_goals,
        "saved": True,
        "extraction_run": extraction_run,
    }


def get_response(
    user_id: str,
    user_message: str,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Send user_id's message to the LLM and return the assistant reply string."""
    result = chat_turn(user_id, user_message, top_k=top_k, run_extraction=False)
    return str(result["reply"])


def extract_facts_from_conversation(user_id: str) -> dict[str, object]:
    """Run incremental, quality-checked fact & goal extraction for user_id."""
    return fact_extractor.run_extraction_for_user(user_id)


def get_user_memory(user_id: str) -> list[dict[str, object]]:
    """Return detailed stored facts for user_id."""
    return db.get_facts_detailed(user_id)


def reinforce_user_fact(
    user_id: str, fact_id: int, boost: float = 0.1
) -> float | None:
    """Boost confidence for a user's fact."""
    return db.reinforce_fact(user_id, fact_id, boost=boost)


def decay_user_fact(
    user_id: str, fact_id: int, penalty: float = 0.3
) -> dict[str, object] | None:
    """Decay confidence for a user's fact and archive if below threshold."""
    return db.decay_fact(user_id, fact_id, penalty=penalty)


def delete_user_fact(user_id: str, fact_id: int) -> bool:
    """Delete a single fact belonging to user_id."""
    return db.delete_fact(user_id, fact_id)


def clear_user_memory(user_id: str) -> int:
    """Delete all stored facts for user_id and return count removed."""
    return db.clear_facts(user_id)


def add_user_goal(
    user_id: str, goal: str, priority: str = "medium"
) -> int | None:
    """Embed and store a new active goal for user_id."""
    clean = (goal or "").strip()
    if not clean:
        return None
    vec = embeddings.embed_text(clean)
    return db.save_goal(user_id, clean, priority=priority, embedding=vec)


def get_user_goals(
    user_id: str, status: str | None = None
) -> list[dict[str, object]]:
    """Return goals for user_id, optionally filtered by status."""
    return db.get_goals(user_id, status=status)


def update_user_goal_status(user_id: str, goal_id: int, status: str) -> bool:
    """Update a goal's status ('active', 'completed', 'paused')."""
    return db.update_goal_status(user_id, goal_id, status)


def delete_user_goal(user_id: str, goal_id: int) -> bool:
    """Delete a goal belonging to user_id."""
    return db.delete_goal(user_id, goal_id)


def list_known_users() -> list[str]:
    """Return all user_ids stored in the database."""
    return db.list_users()


def get_user_messages(user_id: str, limit: int = 50) -> list[dict[str, object]]:
    """Return recent messages with metadata for user_id."""
    return db.get_messages_for_user(user_id, limit=limit)


def get_pipeline_runs(
    user_id: str | None = None, limit: int = 20
) -> list[dict[str, object]]:
    """Return recent fact-extraction pipeline_runs records."""
    return db.get_pipeline_runs(user_id=user_id, limit=limit)


def get_user_watermark(user_id: str) -> int:
    """Return the last processed message id watermark for user_id."""
    return db.get_extraction_watermark(user_id)