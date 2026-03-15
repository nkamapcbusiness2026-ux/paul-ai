"""
app/chatbot_engines/base.py
---------------------------
Abstract base class every chatbot engine must implement.
This ensures all engines are interchangeable (Liskov substitution principle).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ChatContext:
    """Carries conversational context across a single turn."""
    session_id: str           = "default"
    history:    list[dict]    = field(default_factory=list)   # [{role, content}]
    metadata:   dict          = field(default_factory=dict)


@dataclass
class EngineResponse:
    """Standardised response returned by every engine."""
    text:        str
    confidence:  Optional[float] = None
    source:      str             = ""      # which engine produced this
    metadata:    dict            = field(default_factory=dict)


class ChatbotEngine(ABC):
    """
    Base interface for all chatbot engines.

    Subclasses must implement:
        - respond(message, context) -> EngineResponse
        - name property
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine identifier."""

    @abstractmethod
    def respond(self, message: str, context: ChatContext) -> EngineResponse:
        """
        Generate a reply to *message* given *context*.

        Parameters
        ----------
        message : str
            Raw user input.
        context : ChatContext
            Session history and metadata.

        Returns
        -------
        EngineResponse
        """

    # ── Optional lifecycle hooks ──────────────────────────────────────────────

    def train(self) -> None:
        """(Re-)train the engine from its training data.  No-op by default."""

    def load(self) -> None:
        """Load a pre-trained artefact from disk.  No-op by default."""

    def health_check(self) -> bool:
        """Return True if the engine is ready to serve requests."""
        return True

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} engine='{self.name}'>"
