"""
fact_extractor.py
Incremental, idempotent, Pydantic-validated fact extraction pipeline.

Reads only messages newer than a user's stored watermark
(last_processed_message_id), asks the LLM for structured JSON, validates every
candidate fact with Pydantic, rejects and logs invalid or duplicate rows,
persists embeddings + facts, advances the watermark, and logs every run to
pipeline_runs.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

import embeddings
import memory_db as db

logger = logging.getLogger(__name__)

MODEL = "openai/gpt-oss-20b"
MAX_FACT_LENGTH = 200


class ExtractedFact(BaseModel):
    """Schema for a single candidate durable fact emitted by the LLM."""

    fact: str = Field(..., min_length=1, max_length=MAX_FACT_LENGTH)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source_message_id: int | None = None

    @field_validator("fact", mode="before")
    @classmethod
    def _clean_non_empty_fact(cls, value: Any) -> str:
        """Strip whitespace and reject non-string or blank facts."""
        if not isinstance(value, str):
            raise ValueError("fact must be a string")
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("fact must not be empty")
        if len(cleaned) > MAX_FACT_LENGTH:
            raise ValueError(f"fact exceeds max length of {MAX_FACT_LENGTH}")
        return cleaned


class ExtractedGoal(BaseModel):
    """Schema for a single candidate active goal emitted by the LLM."""

    goal: str = Field(..., min_length=1, max_length=MAX_FACT_LENGTH)
    priority: str = Field(default="medium")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    source_message_id: int | None = None

    @field_validator("goal", mode="before")
    @classmethod
    def _clean_non_empty_goal(cls, value: Any) -> str:
        """Strip whitespace and reject non-string or blank goals."""
        if not isinstance(value, str):
            raise ValueError("goal must be a string")
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("goal must not be empty")
        if len(cleaned) > MAX_FACT_LENGTH:
            raise ValueError(f"goal exceeds max length of {MAX_FACT_LENGTH}")
        return cleaned

    @field_validator("priority", mode="before")
    @classmethod
    def _clean_priority(cls, value: Any) -> str:
        """Normalize goal priority into low/medium/high."""
        return db._normalize_priority(str(value) if value is not None else "medium")


class ExtractionEnvelope(BaseModel):
    """Top-level JSON structure returned by the extraction prompt."""

    facts: list[Any] = Field(default_factory=list)
    reinforced_fact_ids: list[int] = Field(default_factory=list)
    corrected_fact_ids: list[int] = Field(default_factory=list)
    goals: list[Any] = Field(default_factory=list)
    completed_goal_ids: list[int] = Field(default_factory=list)


def _strip_code_fences(raw: str) -> str:
    """Remove optional markdown ```json fences around model output."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_extraction_json(raw: str) -> ExtractionEnvelope:
    """Parse and validate the outer JSON envelope from the LLM response."""
    cleaned = _strip_code_fences(raw)
    if not cleaned:
        raise ValueError("Model returned an empty extraction reply.")
    data = json.loads(cleaned)
    return ExtractionEnvelope.model_validate(data)


def validate_candidates(
    candidates: list[Any],
    existing_facts: list[str],
    valid_message_ids: set[int] | None = None,
) -> tuple[list[ExtractedFact], int]:
    """Validate candidate facts with Pydantic and deduplicate after normalization.

    Returns (accepted_facts, rejected_count). Invalid or duplicate rows are logged.
    """
    seen = {db.normalize_fact(f) for f in existing_facts}
    accepted: list[ExtractedFact] = []
    rejected = 0

    for idx, raw_item in enumerate(candidates):
        try:
            item = ExtractedFact.model_validate(raw_item)
        except ValidationError as exc:
            rejected += 1
            logger.warning("Rejected candidate fact #%d (%s): %s", idx, raw_item, exc)
            continue

        norm = db.normalize_fact(item.fact)
        if norm in seen:
            rejected += 1
            logger.warning("Rejected duplicate normalized fact #%d: %r", idx, item.fact)
            continue

        if (
            valid_message_ids is not None
            and item.source_message_id is not None
            and item.source_message_id not in valid_message_ids
        ):
            item = item.model_copy(update={"source_message_id": None})

        seen.add(norm)
        accepted.append(item)

    return accepted, rejected


def validate_goal_candidates(
    candidates: list[Any],
    existing_goals: list[str],
    valid_message_ids: set[int] | None = None,
) -> list[ExtractedGoal]:
    """Validate candidate goals with Pydantic and deduplicate after normalization."""
    seen = {db.normalize_fact(g) for g in existing_goals}
    accepted: list[ExtractedGoal] = []

    for idx, raw_item in enumerate(candidates):
        try:
            item = ExtractedGoal.model_validate(raw_item)
        except ValidationError as exc:
            logger.warning("Rejected candidate goal #%d (%s): %s", idx, raw_item, exc)
            continue

        norm = db.normalize_fact(item.goal)
        if norm in seen:
            continue

        if (
            valid_message_ids is not None
            and item.source_message_id is not None
            and item.source_message_id not in valid_message_ids
        ):
            item = item.model_copy(update={"source_message_id": None})

        seen.add(norm)
        accepted.append(item)

    return accepted


def _build_extraction_prompt(
    messages: list[dict[str, object]],
    existing_facts_with_ids: list[tuple[int, str]],
    active_goals: list[dict[str, object]],
) -> str:
    """Build a structured JSON extraction prompt from incremental messages."""
    conversation_text = "\n".join(
        f"[{m['id']}] {m['role']}: {m['content']}" for m in messages
    )
    existing_text = (
        "\n".join(f"[{fid}] {f}" for fid, f in existing_facts_with_ids)
        if existing_facts_with_ids
        else "None yet."
    )
    goals_text = (
        "\n".join(f"[{g['id']}] ({g.get('priority', 'medium')}) {g['goal']}" for g in active_goals)
        if active_goals
        else "None yet."
    )

    return f"""Extract durable user updates from these new messages:
1. New durable facts (preferences, skill level, ongoing projects, personal context) into "facts". Do NOT repeat already known facts or one-off chat filler.
2. IDs of existing facts clearly confirmed/reinforced in "reinforced_fact_ids".
3. IDs of existing facts contradicted or outdated by new messages in "corrected_fact_ids".
4. Concrete ongoing objectives into "goals" (priority: high/medium/low).
5. IDs of active goals the user completed or dropped in "completed_goal_ids".

Already known facts:
{existing_text}

Active goals:
{goals_text}

New messages:
{conversation_text}

Return ONLY valid JSON matching this exact schema (no prose, no extra keys):
{{"facts": [{{"fact": "short durable fact under {MAX_FACT_LENGTH} chars", "confidence": 0.9, "source_message_id": 123}}], "reinforced_fact_ids": [], "corrected_fact_ids": [], "goals": [{{"goal": "active objective", "priority": "medium", "source_message_id": 123}}], "completed_goal_ids": []}}

If nothing changed, return:
{{"facts": []}}
"""


def run_extraction_for_user(
    user_id: str,
    client=None,
) -> dict[str, object]:
    """Run incremental, idempotent fact & goal extraction for user_id and log pipeline_runs."""
    started_at = datetime.now(timezone.utc)
    watermark = db.get_extraction_watermark(user_id)
    new_messages = db.get_messages_since(user_id, watermark)
    rows_read = len(new_messages)

    if rows_read == 0:
        finished_at = datetime.now(timezone.utc)
        run_id = db.record_pipeline_run(
            user_id=user_id,
            started_at=started_at,
            finished_at=finished_at,
            rows_read=0,
            facts_written=0,
            facts_rejected=0,
            status="noop",
            error=None,
        )
        return {
            "run_id": run_id,
            "user_id": user_id,
            "rows_read": 0,
            "facts_written": 0,
            "facts_rejected": 0,
            "facts_reinforced": 0,
            "facts_decayed": 0,
            "goals_written": 0,
            "goals_completed": 0,
            "status": "noop",
            "watermark": watermark,
            "error": None,
        }

    if client is None:
        import chat_engine

        client = chat_engine.get_client()

    existing_facts_with_ids = db.get_facts_with_ids(user_id)
    existing_facts = [fact for _, fact in existing_facts_with_ids]
    active_goals = db.get_active_goals(user_id)
    existing_goal_texts = [str(g["goal"]) for g in active_goals]
    prompt = _build_extraction_prompt(new_messages, existing_facts_with_ids, active_goals)
    valid_msg_ids = {int(m["id"]) for m in new_messages}

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1200,
            reasoning_effort="low",
        )
        raw_reply = (response.choices[0].message.content or "").strip()
        envelope = parse_extraction_json(raw_reply)
        accepted, rejected = validate_candidates(
            envelope.facts, existing_facts, valid_message_ids=valid_msg_ids
        )

        written = 0
        for item in accepted:
            vec = embeddings.embed_text(item.fact)
            inserted = db.save_fact(
                user_id,
                item.fact,
                source_message_id=item.source_message_id,
                confidence=item.confidence,
                embedding=vec,
            )
            if inserted:
                written += 1
            else:
                rejected += 1
                logger.warning("DB rejected duplicate fact on insert: %r", item.fact)

        reinforced = sum(
            1 for fid in envelope.reinforced_fact_ids if db.reinforce_fact(user_id, fid) is not None
        )
        decayed = sum(
            1 for fid in envelope.corrected_fact_ids if db.decay_fact(user_id, fid) is not None
        )

        accepted_goals = validate_goal_candidates(
            envelope.goals, existing_goal_texts, valid_message_ids=valid_msg_ids
        )
        goals_written = 0
        for goal_item in accepted_goals:
            g_vec = embeddings.embed_text(goal_item.goal)
            gid = db.save_goal(
                user_id,
                goal_item.goal,
                priority=goal_item.priority,
                confidence=goal_item.confidence,
                source_message_id=goal_item.source_message_id,
                embedding=g_vec,
            )
            if gid is not None:
                goals_written += 1

        goals_completed = sum(
            1
            for gid in envelope.completed_goal_ids
            if db.update_goal_status(user_id, gid, "completed")
        )

        new_watermark = max(valid_msg_ids)
        db.set_extraction_watermark(user_id, new_watermark)
        finished_at = datetime.now(timezone.utc)
        run_id = db.record_pipeline_run(
            user_id=user_id,
            started_at=started_at,
            finished_at=finished_at,
            rows_read=rows_read,
            facts_written=written,
            facts_rejected=rejected,
            status="success",
            error=None,
        )
        return {
            "run_id": run_id,
            "user_id": user_id,
            "rows_read": rows_read,
            "facts_written": written,
            "facts_rejected": rejected,
            "facts_reinforced": reinforced,
            "facts_decayed": decayed,
            "goals_written": goals_written,
            "goals_completed": goals_completed,
            "status": "success",
            "watermark": new_watermark,
            "error": None,
        }
    except Exception as exc:
        logger.exception("Fact extraction failed for user %s", user_id)
        finished_at = datetime.now(timezone.utc)
        run_id = db.record_pipeline_run(
            user_id=user_id,
            started_at=started_at,
            finished_at=finished_at,
            rows_read=rows_read,
            facts_written=0,
            facts_rejected=0,
            status="failed",
            error=str(exc),
        )
        return {
            "run_id": run_id,
            "user_id": user_id,
            "rows_read": rows_read,
            "facts_written": 0,
            "facts_rejected": 0,
            "facts_reinforced": 0,
            "facts_decayed": 0,
            "goals_written": 0,
            "goals_completed": 0,
            "status": "failed",
            "watermark": watermark,
            "error": str(exc),
        }
