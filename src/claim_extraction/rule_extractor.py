"""Rule-based sentence-level claim extractor."""

from __future__ import annotations

from typing import List
from src.claim_extraction.base import BaseClaimExtractor
from src.models import Claim
from src.utils.text_utils import split_into_sentences


class RuleClaimExtractor(BaseClaimExtractor):
    """Rule-based extractor that segments responses into sentence-level claims with exact offsets."""

    def __init__(self, max_claims: int = 20) -> None:
        super().__init__(max_claims=max_claims)

    def extract(self, question: str, response: str) -> List[Claim]:
        """Extract sentence-level claims using robust abbreviation-aware boundary splitting."""
        if not response or not response.strip():
            return []

        raw_sentences = split_into_sentences(response)
        raw_claims: List[Claim] = []

        for idx, (sent_text, start, end) in enumerate(raw_sentences):
            # Strip trailing quotation marks and periods for claim text cleanliness
            cleaned_text = sent_text.strip()
            if cleaned_text:
                raw_claims.append(
                    Claim(
                        claim_id=f"claim_{idx}",
                        text=cleaned_text,
                        start_char=start,
                        end_char=end,
                    )
                )

        return self._sanitize_and_deduplicate(raw_claims, response)
