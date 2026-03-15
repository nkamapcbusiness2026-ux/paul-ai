"""
app/memory/sqlite_memory.py
----------------------------
SQLite-backed long-term memory for storing conversation history.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from loguru import logger
from configs.settings import settings


class SQLiteMemory:
    """Thread-safe SQLite conversation store."""

    _lock = threading.Lock()

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = Path(db_path or settings.SQLITE_DB_PATH)
        self._init_db()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT    NOT NULL,
                    role        TEXT    NOT NULL,
                    content     TEXT    NOT NULL,
                    engine      TEXT    DEFAULT '',
                    timestamp   TEXT    NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_session
                ON conversations (session_id)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_preferences (
                    session_id  TEXT PRIMARY KEY,
                    preferences TEXT  DEFAULT '{}'
                )
            """)
            logger.debug("SQLite memory initialised at {}", self.db_path)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    # ── Write ─────────────────────────────────────────────────────────────────

    def save_turn(
        self,
        session_id: str,
        user_message: str,
        bot_response: str,
        engine: str = "",
    ) -> None:
        """Persist a complete user→assistant exchange."""
        ts = datetime.utcnow().isoformat()
        with self._lock, self._connect() as conn:
            conn.executemany(
                """INSERT INTO conversations (session_id, role, content, engine, timestamp)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (session_id, "user",      user_message, engine, ts),
                    (session_id, "assistant", bot_response, engine, ts),
                ],
            )
        logger.debug("Saved turn for session={}", session_id)

    # ── Read ──────────────────────────────────────────────────────────────────

    def get_history(
        self,
        session_id: str,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Return recent messages for *session_id* ordered oldest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, role, content, engine, timestamp
                   FROM conversations
                   WHERE session_id = ?
                   ORDER BY id DESC
                   LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        return [
            {
                "id": r[0], "role": r[1], "content": r[2],
                "engine": r[3], "timestamp": r[4],
            }
            for r in reversed(rows)
        ]

    def get_all_sessions(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM conversations"
            ).fetchall()
        return [r[0] for r in rows]

    def clear_session(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "DELETE FROM conversations WHERE session_id = ?", (session_id,)
            )
        logger.info("Cleared session {}", session_id)

    # ── Short-term (in-memory) helper ─────────────────────────────────────────

    def get_recent_turns(
        self,
        session_id: str,
        n_turns: int = 5,
    ) -> List[Dict[str, str]]:
        """Return the last *n_turns* pairs in LangChain message-dict format."""
        history = self.get_history(session_id, limit=n_turns * 2)
        return [{"role": h["role"], "content": h["content"]} for h in history]
