"""
app/chatbot_engines/ml_based.py
--------------------------------
Stage 3 – Semantic / vector-search chatbot.

Architecture
------------
  • sentence-transformers  – converts text into dense embeddings
  • FAISS                  – efficient nearest-neighbour search
  • Knowledge base         – training_data/knowledge_base.json + intents.json

When the user asks a question, we embed it and retrieve the most semantically
similar entry from the knowledge base.  The retrieved text is returned directly
(no generation) – think of it as a neural FAQ / RAG-retrieval stage.
"""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from app.chatbot_engines.base import ChatbotEngine, ChatContext, EngineResponse
from configs.settings import settings

# Lazy imports – avoid hard crash if optional libs not installed
try:
    import faiss                                          # type: ignore
    from sentence_transformers import SentenceTransformer # type: ignore
    _DEPS_AVAILABLE = True
except ImportError:
    _DEPS_AVAILABLE = False
    logger.warning("MLEngine: 'faiss-cpu' or 'sentence-transformers' not installed. "
                   "Stage 3 will be unavailable.")


class MLEngine(ChatbotEngine):
    """
    Stage 3 – Semantic retrieval engine.

    Builds a FAISS index over the knowledge base on first use (or when
    `train()` is called) and reuses a persisted index on subsequent runs.
    """

    _SIMILARITY_THRESHOLD = 0.40   # cosine similarity minimum (0–1)

    def __init__(self) -> None:
        self._model: Optional[object]       = None
        self._index: Optional[object]       = None   # faiss.Index
        self._documents: list[dict]         = []
        self._doc_texts: list[str]          = []

        if _DEPS_AVAILABLE:
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            self._load_or_build_index()

    @property
    def name(self) -> str:
        return "ml"

    # ── Index management ──────────────────────────────────────────────────────

    def _index_path(self) -> Path:
        return Path(settings.FAISS_INDEX_PATH + ".index")

    def _docs_path(self) -> Path:
        return Path(settings.FAISS_INDEX_PATH + "_docs.pkl")

    def _load_or_build_index(self) -> None:
        if self._index_path().exists() and self._docs_path().exists():
            try:
                self._index = faiss.read_index(str(self._index_path()))
                with self._docs_path().open("rb") as f:
                    self._documents, self._doc_texts = pickle.load(f)
                logger.info("MLEngine: loaded FAISS index ({} docs)", len(self._documents))
                return
            except Exception as e:
                logger.warning("MLEngine: could not load saved index – rebuilding. {}", e)

        self.train()

    def train(self) -> None:
        """Build the FAISS index from the knowledge base + intents."""
        if not _DEPS_AVAILABLE:
            logger.error("MLEngine: dependencies not available, cannot train.")
            return

        docs: list[dict] = []

        # Load knowledge base
        kb_path = settings.TRAINING_DATA_DIR / "knowledge_base.json"
        if kb_path.exists():
            items = json.loads(kb_path.read_text(encoding="utf-8"))
            for item in items:
                docs.append({"text": item["text"], "topic": item.get("topic", "general")})
        else:
            logger.warning("MLEngine: knowledge_base.json not found at {}", kb_path)

        # Also index intent pattern + response pairs
        intents_path = settings.TRAINING_DATA_DIR / "intents.json"
        if intents_path.exists():
            intent_data = json.loads(intents_path.read_text(encoding="utf-8"))
            for intent in intent_data.get("intents", []):
                if intent.get("tag") == "fallback" or not intent.get("responses"):
                    continue
                rep_response = intent["responses"][0]
                for pattern in intent.get("patterns", []):
                    docs.append({
                        "text": rep_response,
                        "topic": intent["tag"],
                        "pattern": pattern,
                    })

        if not docs:
            logger.error("MLEngine: no documents to index!")
            return

        self._documents = docs
        self._doc_texts = [d["text"] for d in docs]

        logger.info("MLEngine: encoding {} documents…", len(self._doc_texts))
        embeddings = self._model.encode(
            self._doc_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner-product == cosine for normalised vecs
        index.add(embeddings)            # type: ignore[arg-type]
        self._index = index

        # Persist
        faiss.write_index(index, str(self._index_path()))
        with self._docs_path().open("wb") as f:
            pickle.dump((self._documents, self._doc_texts), f)

        logger.info("MLEngine: FAISS index built ({} vectors, dim={})", len(docs), dim)

    # ── Inference ─────────────────────────────────────────────────────────────

    def respond(self, message: str, context: ChatContext) -> EngineResponse:
        if not _DEPS_AVAILABLE or self._index is None:
            return EngineResponse(
                text="ML engine not available. Please install faiss-cpu and sentence-transformers.",
                confidence=0.0,
                source=self.name,
            )

        query_vec = self._model.encode(
            [message], normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self._index.search(query_vec, k=3)  # top-3
        top_score = float(scores[0][0])
        top_idx   = int(indices[0][0])

        logger.debug("MLEngine: top_score={:.3f} idx={}", top_score, top_idx)

        if top_score < self._SIMILARITY_THRESHOLD or top_idx < 0:
            return EngineResponse(
                text="I couldn't find a close match in my knowledge base. Could you rephrase?",
                confidence=top_score,
                source=self.name,
            )

        best_doc = self._documents[top_idx]
        answer   = best_doc["text"]
        topic    = best_doc.get("topic", "")

        return EngineResponse(
            text=answer,
            confidence=top_score,
            source=self.name,
            metadata={"topic": topic, "top_k_scores": scores[0].tolist()},
        )

    def health_check(self) -> bool:
        return _DEPS_AVAILABLE and self._index is not None
