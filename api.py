"""
api.py
Thin FastAPI REST interface for the AI Personalized Memory Layer.

All LLM, embedding, extraction, and storage logic lives in chat_engine.py
and below. Route handlers validate payloads with Pydantic and delegate.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

import chat_engine as engine


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    user_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    extract_facts: bool = Field(
        default=True,
        description="Whether to run incremental fact extraction after saving the turn.",
    )

    @field_validator("user_id", "message")
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        """Strip whitespace and reject blank strings."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned


class RetrievedFact(BaseModel):
    """A single semantically retrieved fact injected into the prompt."""

    id: int
    fact: str
    similarity: float
    confidence: float | None = None


class RetrievedGoal(BaseModel):
    """An active user goal injected into the prompt."""

    id: int
    goal: str
    priority: str
    status: str = "active"
    similarity: float | None = None


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    user_id: str
    reply: str
    retrieved_facts: list[RetrievedFact]
    retrieved_goals: list[RetrievedGoal] = Field(default_factory=list)
    saved: bool
    extraction_run: dict[str, Any] | None = None


class FactRecord(BaseModel):
    """Stored memory fact returned by GET /memory/{user_id}."""

    id: int
    fact: str
    source_message_id: int | None = None
    confidence: float
    reinforcement_count: int = 1
    is_active: bool = True
    has_embedding: bool
    created_at: datetime | None = None


class ConfidenceDeltaRequest(BaseModel):
    """Optional delta amount for reinforcing or decaying a fact."""

    amount: float = Field(default=0.1, ge=0.0, le=1.0)


class GoalCreateRequest(BaseModel):
    """Payload for creating a tracked user goal."""

    goal: str = Field(..., min_length=1, max_length=200)
    priority: Literal["low", "medium", "high"] = "medium"

    @field_validator("goal")
    @classmethod
    def _goal_must_not_be_blank(cls, value: str) -> str:
        """Strip whitespace and reject blank goal strings."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("goal must not be empty")
        return cleaned


class GoalStatusUpdateRequest(BaseModel):
    """Payload for updating a goal's status."""

    status: Literal["active", "completed", "paused"]


class MemoryResponse(BaseModel):
    """Response payload for GET /memory/{user_id}."""

    user_id: str
    count: int
    watermark_message_id: int
    facts: list[FactRecord]


class DeleteMemoryResponse(BaseModel):
    """Response payload for DELETE /memory/{user_id}."""

    user_id: str
    deleted_count: int


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    database: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize PostgreSQL schema idempotently on application startup."""
    engine.initialize_storage()
    yield


app = FastAPI(
    title="AI Personalized Memory Layer API",
    description="Per-user semantic memory service with incremental fact extraction, confidence scoring, and goal tracking.",
    version="1.1.0",
    lifespan=lifespan,
)


def _validate_clean_uid(user_id: str) -> str:
    """Validate path user_id and raise HTTP 422 if blank."""
    clean_uid = user_id.strip()
    if not clean_uid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="user_id must not be blank.",
        )
    return clean_uid


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Verify service and database connectivity."""
    try:
        ok = engine.check_health()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unreachable: {exc}",
        ) from exc

    if not ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database health check failed.",
        )
    return HealthResponse(status="ok", database="connected")


@app.post("/chat", response_model=ChatResponse, tags=["memory"])
def chat(payload: ChatRequest) -> ChatResponse:
    """Send a user message, inject relevant stored facts & goals, and optionally extract updates."""
    result = engine.chat_turn(
        user_id=payload.user_id,
        user_message=payload.message,
        top_k=payload.top_k,
        run_extraction=payload.extract_facts,
    )
    retrieved = [RetrievedFact(**item) for item in result["retrieved_facts"]]
    retrieved_goals = [
        RetrievedGoal(**item) for item in result.get("retrieved_goals", [])
    ]
    return ChatResponse(
        user_id=payload.user_id,
        reply=str(result["reply"]),
        retrieved_facts=retrieved,
        retrieved_goals=retrieved_goals,
        saved=bool(result["saved"]),
        extraction_run=result["extraction_run"],
    )


@app.get("/memory/{user_id}", response_model=MemoryResponse, tags=["memory"])
def get_memory(user_id: str) -> MemoryResponse:
    """List all active stored facts and extraction watermark for user_id."""
    clean_uid = _validate_clean_uid(user_id)
    rows = engine.get_user_memory(clean_uid)
    watermark = engine.get_user_watermark(clean_uid)
    facts = [FactRecord(**row) for row in rows]
    return MemoryResponse(
        user_id=clean_uid,
        count=len(facts),
        watermark_message_id=watermark,
        facts=facts,
    )


@app.post("/memory/{user_id}/facts/{fact_id}/reinforce", tags=["memory"])
def reinforce_fact(
    user_id: str, fact_id: int, payload: ConfidenceDeltaRequest | None = None
) -> dict[str, Any]:
    """Boost confidence for a specific fact owned by user_id."""
    clean_uid = _validate_clean_uid(user_id)
    boost = payload.amount if payload else 0.1
    new_conf = engine.reinforce_user_fact(clean_uid, fact_id, boost=boost)
    if new_conf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fact not found for this user.",
        )
    return {"user_id": clean_uid, "fact_id": fact_id, "confidence": new_conf}


@app.post("/memory/{user_id}/facts/{fact_id}/decay", tags=["memory"])
def decay_fact(
    user_id: str, fact_id: int, payload: ConfidenceDeltaRequest | None = None
) -> dict[str, Any]:
    """Penalize confidence for a fact owned by user_id and archive if below threshold."""
    clean_uid = _validate_clean_uid(user_id)
    penalty = payload.amount if payload else 0.3
    res = engine.decay_user_fact(clean_uid, fact_id, penalty=penalty)
    if res is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fact not found for this user.",
        )
    return {"user_id": clean_uid, **res}


@app.delete("/memory/{user_id}/facts/{fact_id}", tags=["memory"])
def delete_single_fact(user_id: str, fact_id: int) -> dict[str, Any]:
    """Delete a single fact belonging to user_id."""
    clean_uid = _validate_clean_uid(user_id)
    if not engine.delete_user_fact(clean_uid, fact_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fact not found for this user.",
        )
    return {"user_id": clean_uid, "deleted_fact_id": fact_id}


@app.delete("/memory/{user_id}", response_model=DeleteMemoryResponse, tags=["memory"])
def delete_memory(user_id: str) -> DeleteMemoryResponse:
    """Delete all stored facts belonging to user_id."""
    clean_uid = _validate_clean_uid(user_id)
    deleted = engine.clear_user_memory(clean_uid)
    return DeleteMemoryResponse(user_id=clean_uid, deleted_count=deleted)


@app.get("/goals/{user_id}", tags=["goals"])
def list_goals(
    user_id: str, goal_status: Literal["active", "completed", "paused"] | None = None
) -> dict[str, Any]:
    """List goals for user_id, optionally filtered by goal_status."""
    clean_uid = _validate_clean_uid(user_id)
    return {"user_id": clean_uid, "goals": engine.get_user_goals(clean_uid, status=goal_status)}


@app.post("/goals/{user_id}", status_code=status.HTTP_201_CREATED, tags=["goals"])
def create_goal(user_id: str, payload: GoalCreateRequest) -> dict[str, Any]:
    """Create a new active goal for user_id."""
    clean_uid = _validate_clean_uid(user_id)
    goal_id = engine.add_user_goal(clean_uid, payload.goal, priority=payload.priority)
    return {"user_id": clean_uid, "goal_id": goal_id, "created": goal_id is not None}


@app.patch("/goals/{user_id}/{goal_id}", tags=["goals"])
def update_goal(
    user_id: str, goal_id: int, payload: GoalStatusUpdateRequest
) -> dict[str, Any]:
    """Update a goal's status ('active', 'completed', 'paused')."""
    clean_uid = _validate_clean_uid(user_id)
    if not engine.update_user_goal_status(clean_uid, goal_id, payload.status):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Goal not found for this user.",
        )
    return {"user_id": clean_uid, "goal_id": goal_id, "status": payload.status}


@app.delete("/goals/{user_id}/{goal_id}", tags=["goals"])
def remove_goal(user_id: str, goal_id: int) -> dict[str, Any]:
    """Delete a goal belonging to user_id."""
    clean_uid = _validate_clean_uid(user_id)
    if not engine.delete_user_goal(clean_uid, goal_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Goal not found for this user.",
        )
    return {"user_id": clean_uid, "deleted_goal_id": goal_id}
