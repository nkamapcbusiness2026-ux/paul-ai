"""
api/main.py
-----------
FastAPI application factory.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Make the project root importable regardless of working directory ──────────
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.routes import router
from configs.settings import settings

# ── Logger ───────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stderr, level=settings.LOG_LEVEL, colorize=True)
logger.add("logs/api.log", rotation="10 MB", retention="7 days", level="DEBUG")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Progressive AI Chatbot Framework – four-stage chatbot API. "
        "Switch engines via POST /api/v1/chat with the `engine` field."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix=settings.API_PREFIX)


@app.on_event("startup")
async def startup() -> None:
    Path("logs").mkdir(exist_ok=True)
    logger.info("🚀 {} v{} started on {}:{}", settings.APP_NAME, settings.APP_VERSION, settings.API_HOST, settings.API_PORT)
    logger.info("Active engine: {}", settings.CHATBOT_MODE.value)
