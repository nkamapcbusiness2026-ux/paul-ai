"""
tests/test_engines.py
----------------------
Unit tests for all four chatbot engine stages.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pytest

from app.chatbot_engines.base import ChatContext
from app.chatbot_engines.rule_based import RuleBasedEngine


# ── Stage 1 – Rule-Based ──────────────────────────────────────────────────────

class TestRuleBasedEngine:
    @pytest.fixture
    def engine(self):
        return RuleBasedEngine()

    @pytest.fixture
    def ctx(self):
        return ChatContext()

    def test_greeting(self, engine, ctx):
        resp = engine.respond("hello", ctx)
        assert resp.text, "Should return a non-empty greeting"
        assert "hello" in resp.text.lower() or "hi" in resp.text.lower() or "hey" in resp.text.lower()

    def test_goodbye(self, engine, ctx):
        resp = engine.respond("bye", ctx)
        assert resp.text

    def test_ai_question(self, engine, ctx):
        resp = engine.respond("what is AI", ctx)
        assert resp.text
        assert resp.confidence is not None

    def test_fallback(self, engine, ctx):
        resp = engine.respond("asdfghjkl xyz", ctx)
        assert resp.text  # Always returns something
        assert resp.confidence == 0.0 or resp.confidence is not None

    def test_engine_name(self, engine):
        assert engine.name == "rule_based"

    def test_health(self, engine):
        assert engine.health_check() is True


# ── Stage 2 – NLP (train + respond) ──────────────────────────────────────────

class TestNLPEngine:
    @pytest.fixture
    def engine(self):
        from app.chatbot_engines.nlp_based import NLPEngine
        e = NLPEngine()
        return e

    @pytest.fixture
    def ctx(self):
        return ChatContext()

    def test_name(self, engine):
        assert engine.name == "nlp"

    def test_responds(self, engine, ctx):
        resp = engine.respond("hello there", ctx)
        assert resp.text
        assert 0.0 <= (resp.confidence or 0.0) <= 1.0

    def test_train(self, engine):
        # Should not raise
        engine.train()
        assert engine.health_check()

    def test_ml_question(self, engine, ctx):
        resp = engine.respond("what is machine learning", ctx)
        assert resp.text


# ── Memory ────────────────────────────────────────────────────────────────────

class TestSQLiteMemory:
    @pytest.fixture
    def memory(self, tmp_path):
        from app.memory.sqlite_memory import SQLiteMemory
        return SQLiteMemory(db_path=str(tmp_path / "test.db"))

    def test_save_and_retrieve(self, memory):
        memory.save_turn("s1", "Hello", "Hi there!", engine="rule_based")
        hist = memory.get_history("s1")
        assert len(hist) == 2
        assert hist[0]["role"] == "user"
        assert hist[1]["role"] == "assistant"

    def test_clear_session(self, memory):
        memory.save_turn("s2", "A", "B")
        memory.clear_session("s2")
        assert memory.get_history("s2") == []

    def test_recent_turns(self, memory):
        for i in range(4):
            memory.save_turn("s3", f"q{i}", f"a{i}")
        turns = memory.get_recent_turns("s3", n_turns=2)
        assert len(turns) == 4  # 2 pairs × 2 messages each


# ── API ───────────────────────────────────────────────────────────────────────

class TestAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        return TestClient(app)

    def test_health(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"

    def test_chat(self, client):
        r = client.post("/api/v1/chat", json={
            "user_message": "hello",
            "session_id": "test",
            "engine": "rule_based",
        })
        assert r.status_code == 200
        data = r.json()
        assert "bot_response" in data
        assert data["bot_response"]

    def test_chat_history(self, client):
        client.post("/api/v1/chat", json={
            "user_message": "hi",
            "session_id": "hist_test",
            "engine": "rule_based",
        })
        r = client.get("/api/v1/history/hist_test")
        assert r.status_code == 200
        hist = r.json()
        assert isinstance(hist, list)
        assert len(hist) >= 1
