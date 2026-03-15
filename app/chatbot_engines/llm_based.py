"""
app/chatbot_engines/llm_based.py
---------------------------------
Stage 4 – LLM-powered AI assistant.

Supports:
  • OpenAI API (GPT-4o-mini by default, configurable)
  • HuggingFace transformers pipeline (local, no API key needed)

LangChain orchestration layer provides:
  • System-prompt injection
  • Conversation memory (in-memory buffer)
  • Tool usage (calculator, date, knowledge-base lookup)
  • Graceful fallback if no LLM key/model available
"""

from __future__ import annotations

import datetime
import math
from typing import Optional

from loguru import logger

from app.chatbot_engines.base import ChatbotEngine, ChatContext, EngineResponse
from configs.settings import settings

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    _LC_AVAILABLE = True
except ImportError:
    _LC_AVAILABLE = False

try:
    from langchain_openai import ChatOpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False

try:
    from langchain_community.llms import HuggingFacePipeline
    from transformers import pipeline as hf_pipeline
    _HF_AVAILABLE = True
except ImportError:
    _HF_AVAILABLE = False


# ── Built-in tools ─────────────────────────────────────────────────────────────

def _tool_calculator(expression: str) -> str:
    """Safely evaluate a simple math expression."""
    try:
        # Restrict to safe math operations
        allowed = set("0123456789+-*/().% ")
        if not all(c in allowed for c in expression):
            return "Error: unsafe expression"
        result = eval(expression, {"__builtins__": None, "math": math})   # noqa: S307
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"


def _tool_current_date(_: str = "") -> str:
    """Return the current date."""
    return datetime.datetime.now().strftime("%A, %B %d, %Y")


_TOOLS: dict[str, object] = {
    "calculator": _tool_calculator,
    "current_date": _tool_current_date,
}

_TOOL_DESCRIPTIONS = """
Available tools (call as: TOOL:<name>(<input>)):
- TOOL:calculator(<math_expression>) – evaluates simple math
- TOOL:current_date() – returns today's date
"""

_SYSTEM_PROMPT = f"""You are an intelligent AI assistant built with LangChain.
You can answer questions, reason step-by-step, generate code, and summarise documents.
{_TOOL_DESCRIPTIONS}
Always be helpful, concise, and accurate. If uncertain say so."""


def _run_tools(text: str) -> str:
    """Parse and execute any TOOL:<name>(<args>) calls in *text*."""
    import re
    pattern = re.compile(r"TOOL:(\w+)\(([^)]*)\)")
    out = text
    for match in pattern.finditer(text):
        name, arg = match.group(1), match.group(2)
        fn = _TOOLS.get(name)
        if fn:
            result = fn(arg)
            out = out.replace(match.group(0), result)
    return out


# ── Engine ────────────────────────────────────────────────────────────────────

class LLMEngine(ChatbotEngine):
    """
    Stage 4 – LangChain-driven LLM assistant.

    Priority order for backend:
      1. OpenAI GPT (if OPENAI_API_KEY is configured)
      2. HuggingFace local pipeline (if transformers + torch available)
      3. Echo fallback (no generation, just confirms receipt)
    """

    def __init__(self) -> None:
        self._llm: Optional[object]  = None
        self._backend: str           = "none"
        self._session_history: dict[str, list] = {}

        self._init_llm()

    @property
    def name(self) -> str:
        return "llm"

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_llm(self) -> None:
        # 1. try OpenAI
        if _OPENAI_AVAILABLE and settings.OPENAI_API_KEY:
            try:
                self._llm = ChatOpenAI(
                    api_key=settings.OPENAI_API_KEY,
                    model=settings.OPENAI_MODEL,
                    temperature=settings.OPENAI_TEMPERATURE,
                    max_tokens=settings.OPENAI_MAX_TOKENS,
                )
                self._backend = "openai"
                logger.info("LLMEngine: using OpenAI backend ({})", settings.OPENAI_MODEL)
                return
            except Exception as e:
                logger.warning("LLMEngine: OpenAI init failed – {}", e)

        # 2. try HuggingFace local
        if _HF_AVAILABLE:
            try:
                pipe = hf_pipeline(
                    "text-generation",
                    model=settings.HF_MODEL_NAME,
                    max_new_tokens=512,
                    device_map="auto",
                )
                self._llm = HuggingFacePipeline(pipeline=pipe)
                self._backend = "huggingface"
                logger.info("LLMEngine: using HuggingFace backend ({})", settings.HF_MODEL_NAME)
                return
            except Exception as e:
                logger.warning("LLMEngine: HuggingFace init failed – {}", e)

        # 3. echo fallback
        self._backend = "echo_fallback"
        logger.warning("LLMEngine: no LLM backend available, using echo fallback. "
                       "Set OPENAI_API_KEY in .env to enable GPT.")

    # ── Session memory ────────────────────────────────────────────────────────

    def _get_messages(self, context: ChatContext, user_message: str) -> list:
        """Build message list for LangChain ChatModel."""
        if not _LC_AVAILABLE:
            return []
        msgs = [SystemMessage(content=_SYSTEM_PROMPT)]
        for turn in context.history[-10:]:   # last 5 exchanges
            role    = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "user":
                msgs.append(HumanMessage(content=content))
            else:
                msgs.append(AIMessage(content=content))
        msgs.append(HumanMessage(content=user_message))
        return msgs

    # ── Inference ─────────────────────────────────────────────────────────────

    def respond(self, message: str, context: ChatContext) -> EngineResponse:
        # Echo fallback
        if self._backend == "echo_fallback" or self._llm is None:
            return EngineResponse(
                text=(
                    "⚠️ No LLM backend configured.\n\n"
                    "To enable full AI responses:\n"
                    "• Set `OPENAI_API_KEY=<your-key>` in your `.env` file\n"
                    "• Or install `transformers` + `torch` for a local model\n\n"
                    f"You said: *{message}*"
                ),
                confidence=0.0,
                source=self.name,
                metadata={"backend": self._backend},
            )

        try:
            if self._backend == "openai" and _LC_AVAILABLE:
                msgs   = self._get_messages(context, message)
                result = self._llm.invoke(msgs)
                text   = result.content
            elif self._backend == "huggingface":
                # Build a simple text prompt
                history_str = "\n".join(
                    f"{t['role'].capitalize()}: {t['content']}"
                    for t in context.history[-6:]
                )
                prompt = (
                    f"System: {_SYSTEM_PROMPT}\n{history_str}\n"
                    f"User: {message}\nAssistant:"
                )
                text = self._llm.invoke(prompt)
            else:
                text = f"[LLM echo] {message}"

            # Execute any embedded tool calls
            text = _run_tools(text)

            return EngineResponse(
                text=text,
                confidence=1.0,
                source=self.name,
                metadata={"backend": self._backend},
            )

        except Exception as e:
            logger.error("LLMEngine: inference error – {}", e)
            return EngineResponse(
                text=f"I encountered an error: {e}",
                confidence=0.0,
                source=self.name,
            )

    def health_check(self) -> bool:
        return self._llm is not None
