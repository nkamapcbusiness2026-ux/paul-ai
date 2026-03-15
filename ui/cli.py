"""
ui/cli.py
---------
Command-line interface for the AI Chatbot.
Runs an interactive REPL loop backed by the ChatbotService.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loguru import logger

from app.models.schemas import ChatRequest
from app.services.chatbot_service import ChatbotService
from configs.settings import ChatbotMode, settings

logger.remove()
logger.add(sys.stderr, level="ERROR")  # Quiet mode for CLI

_BANNER = """
╔══════════════════════════════════════════════════════════╗
║           🤖  Progressive AI Chatbot Framework           ║
║                                                          ║
║  Commands:  /mode <rule|nlp|ml|llm>  – switch engine     ║
║             /history                 – show session log  ║
║             /clear                   – clear session     ║
║             /quit  or  Ctrl+C        – exit              ║
╚══════════════════════════════════════════════════════════╝
"""

_ENGINE_LABELS = {
    "rule_based": "Stage 1 – Rule-Based",
    "nlp":        "Stage 2 – NLP",
    "ml":         "Stage 3 – ML Vector",
    "llm":        "Stage 4 – LLM",
}


def run_cli(session_id: str = "cli_session") -> None:
    service = ChatbotService()
    current_engine: str = settings.CHATBOT_MODE.value

    print(_BANNER)
    print(f"  Active engine : {_ENGINE_LABELS.get(current_engine, current_engine)}")
    print(f"  Session ID    : {session_id}")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye! 👋")
            break

        if not user_input:
            continue

        # ── Built-in commands ─────────────────────────────────────────────────
        if user_input.startswith("/"):
            parts = user_input.split()
            cmd   = parts[0].lower()

            if cmd == "/quit":
                print("Goodbye! 👋")
                break

            elif cmd == "/mode" and len(parts) > 1:
                mode_arg = parts[1].lower()
                valid    = [m.value for m in ChatbotMode]
                if mode_arg in valid:
                    current_engine = mode_arg
                    print(f"  ✅ Switched to: {_ENGINE_LABELS.get(mode_arg, mode_arg)}\n")
                else:
                    print(f"  ❌ Unknown mode. Valid options: {valid}\n")
                continue

            elif cmd == "/history":
                hist = service.get_history(session_id, limit=20)
                if not hist:
                    print("  (no history yet)\n")
                else:
                    print()
                    for turn in hist:
                        role_label = "You" if turn["role"] == "user" else "Bot"
                        print(f"  [{turn['timestamp']}] {role_label}: {turn['content']}")
                    print()
                continue

            elif cmd == "/clear":
                service._memory.clear_session(session_id)
                print("  ✅ Session cleared.\n")
                continue

            else:
                print("  ❓ Unknown command. Type /quit to exit.\n")
                continue

        # ── Regular chat ──────────────────────────────────────────────────────
        response = service.chat(ChatRequest(
            user_message=user_input,
            session_id=session_id,
            engine=current_engine,
        ))
        confidence_str = (
            f"  [{response.engine_used} | conf={response.confidence:.2f}]"
            if response.confidence is not None
            else f"  [{response.engine_used}]"
        )
        print(f"Bot: {response.bot_response}")
        print(confidence_str)
        print()


if __name__ == "__main__":
    run_cli()
