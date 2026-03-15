"""
app/services/chatbot_service.py
--------------------------------
High-level service layer that connects the engine, memory, and logger.
The API and CLI both call this service — they never touch engines directly.
"""

from __future__ import annotations

from loguru import logger

from app.chatbot_engines.base import ChatContext, EngineResponse
from app.core.engine_factory import EngineFactory
from app.memory.sqlite_memory import SQLiteMemory
from app.models.schemas import ChatRequest, ChatResponse
from configs.settings import settings


class ChatbotService:
    """Orchestrates a chat turn end-to-end."""

    def __init__(self) -> None:
        self._memory = SQLiteMemory()

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, request: ChatRequest) -> ChatResponse:
        """
        Process one user message and return a structured response.

        Steps:
          1. Load session history from memory
          2. Select engine (request override or settings default)
          3. Generate response
          4. Persist turn to memory
          5. Return ChatResponse
        """
        engine_mode = request.engine or settings.CHATBOT_MODE

        try:
            engine = EngineFactory.get(engine_mode)
        except ValueError as e:
            logger.error("ChatbotService: bad engine – {}", e)
            return ChatResponse(
                user_message=request.user_message,
                bot_response=f"Unknown engine: {engine_mode}",
                confidence=0.0,
                engine_used=str(engine_mode),
                session_id=request.session_id,
            )

        history = self._memory.get_recent_turns(request.session_id, n_turns=10)
        context = ChatContext(
            session_id=request.session_id,
            history=history,
        )

        result: EngineResponse = engine.respond(request.user_message, context)

        # Persist
        self._memory.save_turn(
            session_id=request.session_id,
            user_message=request.user_message,
            bot_response=result.text,
            engine=engine.name,
        )

        logger.info(
            "[{}] {} → confidence={:.2f}",
            engine.name,
            request.user_message[:50],
            result.confidence or 0.0,
        )

        return ChatResponse(
            user_message=request.user_message,
            bot_response=result.text,
            confidence=result.confidence,
            engine_used=engine.name,
            session_id=request.session_id,
        )

    def get_history(self, session_id: str, limit: int = 50) -> list[dict]:
        return self._memory.get_history(session_id, limit=limit)

    def train(self, engine_name: str) -> tuple[bool, str]:
        """Trigger training for *engine_name* and return (success, message)."""
        try:
            engine = EngineFactory.get(engine_name)
            engine.train()
            return True, f"Engine '{engine_name}' trained successfully."
        except Exception as e:
            logger.error("Training failed: {}", e)
            return False, str(e)
