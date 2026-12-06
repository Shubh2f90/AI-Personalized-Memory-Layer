"""
api.py
Thin FastAPI REST interface for the AI Personalized Memory Layer.

All LLM, embedding, extraction, and storage logic lives in chat_engine.py
and below. Route handlers validate payloads with Pydantic and delegate.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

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


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    user_id: str
    reply: str
    retrieved_facts: list[RetrievedFact]
    saved: bool
    extraction_run: dict[str, Any] | None = None


class FactRecord(BaseModel):
    """Stored memory fact returned by GET /memory/{user_id}."""

    id: int
    fact: str
    source_message_id: int | None = None
    confidence: float
    has_embedding: bool
    created_at: datetime | None = None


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
    description="Per-user semantic memory service with incremental fact extraction.",
    version="1.0.0",
    lifespan=lifespan,
)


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
    """Send a user message, inject relevant stored facts, and optionally extract new facts."""
    result = engine.chat_turn(
        user_id=payload.user_id,
        user_message=payload.message,
        top_k=payload.top_k,
        run_extraction=payload.extract_facts,
    )
    retrieved = [RetrievedFact(**item) for item in result["retrieved_facts"]]
    return ChatResponse(
        user_id=payload.user_id,
        reply=str(result["reply"]),
        retrieved_facts=retrieved,
        saved=bool(result["saved"]),
        extraction_run=result["extraction_run"],
    )


@app.get("/memory/{user_id}", response_model=MemoryResponse, tags=["memory"])
def get_memory(user_id: str) -> MemoryResponse:
    """List all stored facts and extraction watermark for user_id."""
    clean_uid = user_id.strip()
    if not clean_uid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="user_id must not be blank.",
        )
    rows = engine.get_user_memory(clean_uid)
    watermark = engine.get_user_watermark(clean_uid)
    facts = [FactRecord(**row) for row in rows]
    return MemoryResponse(
        user_id=clean_uid,
        count=len(facts),
        watermark_message_id=watermark,
        facts=facts,
    )


@app.delete("/memory/{user_id}", response_model=DeleteMemoryResponse, tags=["memory"])
def delete_memory(user_id: str) -> DeleteMemoryResponse:
    """Delete all stored facts belonging to user_id."""
    clean_uid = user_id.strip()
    if not clean_uid:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="user_id must not be blank.",
        )
    deleted = engine.clear_user_memory(clean_uid)
    return DeleteMemoryResponse(user_id=clean_uid, deleted_count=deleted)
