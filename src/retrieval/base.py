"""Abstract base retriever interfaces and NullRetriever."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Protocol, runtime_checkable
import numpy as np

from src.models import Claim, Evidence


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Protocol for pluggable embedding models."""

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of text strings into a 2D float32 numpy array [N, D]."""
        ...


class BaseRetriever(ABC):
    """Abstract interface for evidence retrieval."""

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k

    def index_context(self, context: str) -> None:
        """Index a provided context document (no-op for web/open-domain retrievers)."""
        pass

    @abstractmethod
    def retrieve(self, claim: Claim, question: str = "") -> List[Evidence]:
        """Retrieve the top-k most relevant evidence snippets for a claim.

        Args:
            claim: The atomic claim to find evidence for.
            question: Optional user question providing background context.

        Returns:
            List of Evidence objects, sorted in descending order of relevance.
        """
        pass


class NullRetriever(BaseRetriever):
    """No-op retriever that always returns an empty evidence list."""

    def retrieve(self, claim: Claim, question: str = "") -> List[Evidence]:
        return []
