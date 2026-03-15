"""
configs/settings.py
-------------------
Centralised application configuration driven by environment variables / .env.
Use  `from configs.settings import settings`  anywhere in the project.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ChatbotMode(str, Enum):
    """Selects which engine powers the bot."""
    RULE_BASED = "rule_based"
    NLP        = "nlp"
    ML         = "ml"
    LLM        = "llm"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────────
    APP_NAME: str         = "AI Chatbot"
    APP_VERSION: str      = "1.0.0"
    DEBUG: bool           = False
    LOG_LEVEL: str        = "INFO"

    # ── Active Engine ─────────────────────────────────────────────────────────
    CHATBOT_MODE: ChatbotMode = ChatbotMode.RULE_BASED

    # ── Paths ─────────────────────────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    TRAINING_DATA_DIR: Path = BASE_DIR / "training_data"
    MODELS_DIR: Path        = BASE_DIR / "app" / "models" / "saved"

    # ── Database / Memory ─────────────────────────────────────────────────────
    SQLITE_DB_PATH: str = "chatbot_memory.db"
    REDIS_URL: str      = "redis://localhost:6379/0"

    # ── LLM / OpenAI ─────────────────────────────────────────────────────────
    OPENAI_API_KEY: str       = ""
    OPENAI_MODEL: str         = "gpt-4o-mini"
    OPENAI_TEMPERATURE: float = 0.7
    OPENAI_MAX_TOKENS: int    = 1024

    # ── HuggingFace ───────────────────────────────────────────────────────────
    HF_MODEL_NAME: str = "microsoft/DialoGPT-medium"

    # ── Embedding Model (Stage 3) ─────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    FAISS_INDEX_PATH: str = "faiss_index"

    # ── API ───────────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_PREFIX: str = "/api/v1"


settings = Settings()
