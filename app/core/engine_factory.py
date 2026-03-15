"""
app/core/engine_factory.py
---------------------------
Creates and caches chatbot engine instances.
The factory is the single point of engine lifecycle management.
"""

from __future__ import annotations

from loguru import logger

from app.chatbot_engines.base import ChatbotEngine
from configs.settings import ChatbotMode, settings


class EngineFactory:
    """Singleton-style factory that caches engine instances."""

    _cache: dict[str, ChatbotEngine] = {}

    @classmethod
    def get(cls, mode: str | ChatbotMode | None = None) -> ChatbotEngine:
        """Return a (cached) engine for *mode*."""
        if mode is None:
            mode = settings.CHATBOT_MODE

        key = str(mode)
        if key not in cls._cache:
            cls._cache[key] = cls._create(key)

        return cls._cache[key]

    @classmethod
    def _create(cls, key: str) -> ChatbotEngine:
        from app.chatbot_engines.rule_based import RuleBasedEngine
        from app.chatbot_engines.nlp_based  import NLPEngine
        from app.chatbot_engines.ml_based   import MLEngine
        from app.chatbot_engines.llm_based  import LLMEngine

        mapping: dict[str, type[ChatbotEngine]] = {
            ChatbotMode.RULE_BASED: RuleBasedEngine,
            ChatbotMode.NLP:        NLPEngine,
            ChatbotMode.ML:         MLEngine,
            ChatbotMode.LLM:        LLMEngine,
        }

        # Normalise key
        for mode_val, engine_cls in mapping.items():
            if key in (mode_val, mode_val.value, str(mode_val)):
                logger.info("EngineFactory: creating {}", engine_cls.__name__)
                return engine_cls()

        raise ValueError(f"Unknown engine mode: {key!r}")

    @classmethod
    def clear_cache(cls) -> None:
        cls._cache.clear()
