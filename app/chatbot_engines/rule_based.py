"""
app/chatbot_engines/rule_based.py
---------------------------------
Stage 1 – Rule-based chatbot using regex pattern matching and keyword intent
mapping powered by NLTK for basic tokenisation / normalisation.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import nltk
from loguru import logger

from app.chatbot_engines.base import ChatbotEngine, ChatContext, EngineResponse
from configs.settings import settings

# Download required NLTK data (one-time, silent)
for _pkg in ("punkt", "stopwords", "wordnet"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if _pkg == "punkt" else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)


# ── Built-in rules (regex → response templates) ───────────────────────────────
_BUILTIN_RULES: list[tuple[str, list[str]]] = [
    # Greetings
    (r"\b(hi|hello|hey|howdy|hiya|what[' ]?s up)\b",
     ["Hello! How can I help you today?",
      "Hey there! What can I do for you?"]),

    # Goodbyes
    (r"\b(bye|goodbye|farewell|see you|later|quit|exit)\b",
     ["Goodbye! Have a wonderful day!",
      "Take care! Come back anytime."]),

    # Thanks
    (r"\b(thanks|thank you|appreciate|cheers)\b",
     ["You're welcome!", "Happy to help!", "Anytime!"]),

    # Help
    (r"\b(help|what can you do|how can you help)\b",
     ["I can chat with you, answer questions about AI/ML, and more. Just ask!",
      "Ask me anything about artificial intelligence, machine learning, or just have a conversation!"]),

    # AI questions
    (r"\bwhat.*(is|are).*\b(artificial intelligence|ai)\b",
     ["Artificial Intelligence is the simulation of human intelligence in machines – "
      "enabling them to reason, learn, and solve problems."]),

    # ML questions
    (r"\bwhat.*(is|are).*\b(machine learning|ml)\b",
     ["Machine Learning is a branch of AI where models learn patterns from data "
      "and improve over time without explicit programming."]),

    # NLP questions
    (r"\bwhat.*(is|are).*\b(natural language processing|nlp)\b",
     ["Natural Language Processing (NLP) enables computers to understand, interpret, "
      "and generate human language."]),

    # Deep learning
    (r"\bwhat.*(is|are).*\b(deep learning|neural network)\b",
     ["Deep Learning uses multi-layer neural networks to learn complex data representations, "
      "powering vision, speech, and language models."]),

    # Bot identity
    (r"\b(who are you|what are you|your name|tell me about yourself|are you (a bot|human))\b",
     ["I'm an AI Chatbot built with Python! I can answer questions and have a conversation.",
      "I'm your friendly AI assistant – built on a multi-stage Python chatbot framework."]),

    # Jokes
    (r"\b(joke|funny|laugh|humou?r)\b",
     ["Why did the AI go to school? To improve its neural network! 🤖",
      "What do you call an AI that sings? A-Dell! 😄",
      "Why did the ML model break up with the dataset? Too many overfitting issues! 😂"]),

    # Weather
    (r"\b(weather|temperature|forecast|rain|sunny)\b",
     ["I don't have real-time data, but you can check a weather service like weather.com."]),

    # Time
    (r"\bwhat.*(time|clock)\b",
     ["I can't check the time directly – your device's clock is the best source!"]),
]


class RuleBasedEngine(ChatbotEngine):
    """
    Stage 1 – Simple rule-based chatbot.

    Combines:
    * compiled regex rules (fast path)
    * intent lookup from training_data/intents.json (keyword path)
    """

    def __init__(self) -> None:
        self._rules: list[tuple[re.Pattern, list[str]]] = [
            (re.compile(pattern, re.IGNORECASE), responses)
            for pattern, responses in _BUILTIN_RULES
        ]
        self._intents: list[dict] = []
        self._load_intents()

    @property
    def name(self) -> str:
        return "rule_based"

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_intents(self) -> None:
        intents_path = settings.TRAINING_DATA_DIR / "intents.json"
        if intents_path.exists():
            data = json.loads(intents_path.read_text(encoding="utf-8"))
            self._intents = data.get("intents", [])
            logger.info("RuleBasedEngine: loaded {} intents", len(self._intents))
        else:
            logger.warning("RuleBasedEngine: intents.json not found at {}", intents_path)

    # ── Inference ─────────────────────────────────────────────────────────────

    def respond(self, message: str, context: ChatContext) -> EngineResponse:
        clean = message.strip().lower()

        # 1. Regex rules (highest priority)
        for pattern, responses in self._rules:
            if pattern.search(clean):
                reply = random.choice(responses)
                logger.debug("Rule match → {}", reply[:60])
                return EngineResponse(
                    text=reply, confidence=1.0, source=self.name
                )

        # 2. Intent keyword lookup
        tokens = set(re.findall(r"\w+", clean))
        best_intent = None
        best_score  = 0

        for intent in self._intents:
            if intent.get("tag") == "fallback":
                continue
            for pattern_text in intent.get("patterns", []):
                pattern_tokens = set(re.findall(r"\w+", pattern_text.lower()))
                overlap = len(tokens & pattern_tokens)
                if overlap > best_score:
                    best_score  = overlap
                    best_intent = intent

        if best_intent and best_score > 0:
            reply = random.choice(best_intent["responses"])
            confidence = min(1.0, best_score / max(len(tokens), 1))
            logger.debug("Intent match '{}' score={} → {}", best_intent["tag"], best_score, reply[:60])
            return EngineResponse(
                text=reply, confidence=confidence, source=self.name
            )

        # 3. Fallback
        fallback_intent = next(
            (i for i in self._intents if i.get("tag") == "fallback"), None
        )
        fallback_responses = (
            fallback_intent["responses"]
            if fallback_intent
            else ["I'm not sure I understand. Could you rephrase that?"]
        )
        return EngineResponse(
            text=random.choice(fallback_responses),
            confidence=0.0,
            source=self.name,
        )
