"""
api/routes.py
--------------
FastAPI router – all chatbot API endpoints live here.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from loguru import logger

from app.models.schemas import (
    ChatRequest, ChatResponse,
    HealthResponse, HistoryEntry, TrainRequest, TrainResponse,
)
from app.services.chatbot_service import ChatbotService
from configs.settings import settings

router = APIRouter()
_service = ChatbotService()


# ── Health ────────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """Returns API status and active engine."""
    return HealthResponse(
        status="ok",
        version=settings.APP_VERSION,
        active_engine=settings.CHATBOT_MODE.value,
    )


# ── Chat ──────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Send a message and receive a bot response.

    - **user_message**: Raw user text
    - **session_id**: Conversation session identifier (default: "default")
    - **engine**: Optional engine override (rule_based | nlp | ml | llm)
    """
    try:
        return _service.chat(request)
    except Exception as e:
        logger.error("Chat endpoint error: {}", e)
        raise HTTPException(status_code=500, detail=str(e)) from e


# ── History ───────────────────────────────────────────────────────────────────

@router.get("/history/{session_id}", tags=["Chat"])
async def history(session_id: str, limit: int = 50) -> list[dict]:
    """Retrieve conversation history for a session."""
    return _service.get_history(session_id, limit=limit)


# ── Training ──────────────────────────────────────────────────────────────────

@router.post("/train", response_model=TrainResponse, tags=["Training"])
async def train(request: TrainRequest) -> TrainResponse:
    """Trigger training / index-building for the specified engine."""
    success, message = _service.train(request.engine)
    return TrainResponse(success=success, message=message, engine=request.engine)
