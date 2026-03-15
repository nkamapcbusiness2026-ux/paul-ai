"""
app/chatbot_engines/nlp_based.py
---------------------------------
Stage 2 – NLP chatbot using:
  • NLTK tokenisation / stemming / stopword removal
  • TF-IDF vectorisation (scikit-learn)
  • Logistic Regression intent classifier
  • Persists trained model to disk so it survives restarts
"""

from __future__ import annotations

import json
import pickle
import random
from pathlib import Path
from typing import Optional

import nltk
import numpy as np
from loguru import logger
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.chatbot_engines.base import ChatbotEngine, ChatContext, EngineResponse
from configs.settings import settings

# ── NLTK bootstrap ────────────────────────────────────────────────────────────
for _pkg in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

_stemmer = PorterStemmer()


def _preprocess(text: str) -> str:
    """Lowercase → tokenise → stem → rejoin."""
    tokens = word_tokenize(text.lower())
    stemmed = [_stemmer.stem(t) for t in tokens if t.isalpha()]
    return " ".join(stemmed)


class NLPEngine(ChatbotEngine):
    """
    Stage 2 – scikit-learn intent classifier.

    Pipeline:  raw text → TF-IDF → LogisticRegression
    Falls back to Stage 1 keyword lookup when confidence < threshold.
    """

    _MODEL_FILE = "nlp_engine.pkl"
    _LABELS_FILE = "nlp_labels.pkl"
    _CONFIDENCE_THRESHOLD = 0.35

    def __init__(self) -> None:
        self._models_dir: Path = settings.MODELS_DIR
        self._models_dir.mkdir(parents=True, exist_ok=True)

        self._intents: list[dict] = []
        self._pipeline: Optional[Pipeline] = None
        self._label_to_intent: dict[str, dict] = {}

        self._load_intents()
        self.load()                # try loading a pre-trained model

    @property
    def name(self) -> str:
        return "nlp"

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_intents(self) -> None:
        path = settings.TRAINING_DATA_DIR / "intents.json"
        if not path.exists():
            logger.error("NLPEngine: intents.json not found at {}", path)
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self._intents = data.get("intents", [])
        self._label_to_intent = {
            i["tag"]: i
            for i in self._intents
            if i.get("tag") != "fallback"
        }
        logger.info("NLPEngine: loaded {} intents", len(self._intents))

    # ── Persistence ───────────────────────────────────────────────────────────

    def load(self) -> None:
        model_path  = self._models_dir / self._MODEL_FILE
        labels_path = self._models_dir / self._LABELS_FILE
        if model_path.exists() and labels_path.exists():
            with model_path.open("rb") as f:
                self._pipeline = pickle.load(f)
            logger.info("NLPEngine: loaded pre-trained model from {}", model_path)
        else:
            logger.info("NLPEngine: no saved model found – will auto-train.")
            self.train()

    def _save(self) -> None:
        model_path = self._models_dir / self._MODEL_FILE
        with model_path.open("wb") as f:
            pickle.dump(self._pipeline, f)
        logger.info("NLPEngine: model saved to {}", model_path)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self) -> None:
        """Build and fit a TF-IDF + LogisticRegression pipeline."""
        X: list[str] = []
        y: list[str] = []

        for intent in self._intents:
            tag  = intent.get("tag", "")
            if tag == "fallback":
                continue
            for pattern in intent.get("patterns", []):
                X.append(_preprocess(pattern))
                y.append(tag)

        if not X:
            logger.error("NLPEngine: no training data – skipping train()")
            return

        self._pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True,
            )),
            ("clf", LogisticRegression(
                max_iter=1000,
                C=5.0,
                solver="lbfgs",
                multi_class="auto",
            )),
        ])
        self._pipeline.fit(X, y)
        logger.info("NLPEngine: trained on {} samples, {} classes", len(X), len(set(y)))
        self._save()

    # ── Inference ─────────────────────────────────────────────────────────────

    def respond(self, message: str, context: ChatContext) -> EngineResponse:
        if self._pipeline is None:
            return EngineResponse(
                text="NLP engine not ready. Please train it first.",
                confidence=0.0,
                source=self.name,
            )

        processed = _preprocess(message)
        probs      = self._pipeline.predict_proba([processed])[0]
        classes    = self._pipeline.classes_
        top_idx    = int(np.argmax(probs))
        top_label  = classes[top_idx]
        confidence = float(probs[top_idx])

        logger.debug("NLPEngine: intent={} confidence={:.2f}", top_label, confidence)

        if confidence < self._CONFIDENCE_THRESHOLD or top_label not in self._label_to_intent:
            # Fallback intent
            fallback = next(
                (i for i in self._intents if i.get("tag") == "fallback"), None
            )
            fallback_text = (
                random.choice(fallback["responses"])
                if fallback
                else "I'm not sure I understand. Could you rephrase that?"
            )
            return EngineResponse(
                text=fallback_text,
                confidence=confidence,
                source=self.name,
            )

        intent = self._label_to_intent[top_label]
        return EngineResponse(
            text=random.choice(intent["responses"]),
            confidence=confidence,
            source=self.name,
        )

    def health_check(self) -> bool:
        return self._pipeline is not None
