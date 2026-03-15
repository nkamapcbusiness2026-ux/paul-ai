"""
main.py
--------
Project entry-point. Dispatch to CLI, API server, or Streamlit UI.

Usage:
    python main.py              → start interactive CLI
    python main.py --api        → start FastAPI server
    python main.py --ui         → launch Streamlit UI
    python main.py --train nlp  → train the NLP engine
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    args = sys.argv[1:]

    if "--api" in args:
        import uvicorn
        from configs.settings import settings
        uvicorn.run(
            "api.main:app",
            host=settings.API_HOST,
            port=settings.API_PORT,
            reload=settings.DEBUG,
        )

    elif "--ui" in args:
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "web.py")],
            check=False,
        )

    elif "--train" in args:
        from app.services.chatbot_service import ChatbotService
        idx = args.index("--train")
        engine_name = args[idx + 1] if idx + 1 < len(args) else "nlp"
        svc = ChatbotService()
        ok, msg = svc.train(engine_name)
        print("✅" if ok else "❌", msg)

    else:
        from ui.cli import run_cli
        run_cli()


if __name__ == "__main__":
    main()
