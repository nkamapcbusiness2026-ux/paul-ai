"""
app/models/schemas.py
---------------------
Pydantic data-transfer objects used by the API and internally between layers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── Requests ──────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    user_message: str        = Field(..., min_length=1, max_length=4096)
    session_id: str          = Field(default="default")
    engine: Optional[str]    = Field(default=None, description="Override the active engine")


class TrainRequest(BaseModel):
    engine: str              = Field(..., description="Engine to train: nlp | ml | llm")


# ── Responses ─────────────────────────────────────────────────────────────────

class ChatResponse(BaseModel):
    user_message: str
    bot_response: str
    confidence: Optional[float] = None
    engine_used: str
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HistoryEntry(BaseModel):
    id: int
    session_id: str
    role: str               # "user" | "assistant"
    content: str
    timestamp: datetime


class HealthResponse(BaseModel):
    status: str
    version: str
    active_engine: str


class TrainResponse(BaseModel):
    success: bool
    message: str
    engine: str
