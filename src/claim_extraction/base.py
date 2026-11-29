"""Abstract base class for claim extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Set
from src.models import Claim


class BaseClaimExtractor(ABC):
    """Abstract interface for extracting atomic claims from an LLM response."""

    def __init__(self, max_claims: int = 20) -> None:
        self.max_claims = max_claims

    @abstractmethod
    def extract(self, question: str, response: str) -> List[Claim]:
        """Extract atomic, verifiable claims from the response text.

        Args:
            question: The original user question or prompt.
            response: The LLM-generated response.

        Returns:
            A list of validated Claim objects with character offsets in `response`.
        """
        pass

    def _sanitize_and_deduplicate(
        self,
        raw_claims: List[Claim],
        response: str,
    ) -> List[Claim]:
        """Deduplicate claims, re-index claim_ids, enforce max_claims, and validate offsets."""
        if not response or not response.strip():
            return []

        resp_len = len(response)
        seen_texts: Set[str] = set()
        sanitized: List[Claim] = []

        for c in raw_claims:
            clean_text = c.text.strip()
            if not clean_text:
                continue

            normalized_key = clean_text.lower()
            if normalized_key in seen_texts:
                continue
            seen_texts.add(normalized_key)

            # Ensure offsets are strictly within response bounds and non-empty
            start = max(0, min(c.start_char, resp_len - 1))
            end = max(start + 1, min(c.end_char, resp_len))

            sanitized.append(
                Claim(
                    claim_id=f"claim_{len(sanitized)}",
                    text=clean_text,
                    decontextualized_text=c.decontextualized_text,
                    start_char=start,
                    end_char=end,
                )
            )

            if len(sanitized) >= self.max_claims:
                break

        return sanitized
