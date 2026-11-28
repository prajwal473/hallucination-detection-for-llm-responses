"""Rule-based sentence-level claim extractor."""

from __future__ import annotations

import re
from typing import List
from src.claim_extraction.base import BaseClaimExtractor
from src.models import Claim
from src.utils.text_utils import is_heading, split_into_sentences, strip_emojis_and_bullets


class RuleClaimExtractor(BaseClaimExtractor):
    """Rule-based extractor that segments responses into sentence/bullet claims with exact offsets."""

    def __init__(self, max_claims: int = 20) -> None:
        super().__init__(max_claims=max_claims)

    def extract(self, question: str, response: str) -> List[Claim]:
        """Extract claims by splitting on newlines and bullet markers, cleaning text while preserving spans."""
        if not response or not response.strip():
            return []

        # 1. Split on newlines first to preserve line blocks and their exact offsets
        line_matches = list(re.finditer(r"[^\r\n]+", response))
        raw_claims: List[Claim] = []
        claim_idx = 0

        bullet_pattern = re.compile(
            r"(?=(?:^|\s)(?:[\u2022\u2023\u25E6\u2043\u2219\*\-\+\·\▪\▫\–\—]|\d+[\.\)]|\([0-9]+\))\s+)"
        )

        for line_match in line_matches:
            line_str = line_match.group(0)
            line_start = line_match.start()
            line_end = line_match.end()

            # Skip empty or whitespace-only lines
            if not line_str.strip():
                continue

            # Drop headings like "Key dates:"
            if is_heading(line_str):
                continue

            # Check if line contains inline bullet markers (e.g. "• Claim 1 • Claim 2")
            split_points = [m.start() for m in bullet_pattern.finditer(line_str)]
            if len(split_points) > 1:
                chunk_spans = []
                for i in range(len(split_points)):
                    c_start = split_points[i]
                    c_end = split_points[i + 1] if i + 1 < len(split_points) else len(line_str)
                    chunk_spans.append((c_start, c_end))
            else:
                chunk_spans = [(0, len(line_str))]

            for c_start, c_end in chunk_spans:
                chunk_text = line_str[c_start:c_end].strip()
                if not chunk_text or is_heading(chunk_text):
                    continue

                abs_chunk_start = line_start + line_str.find(chunk_text, c_start)
                abs_chunk_end = abs_chunk_start + len(chunk_text)

                # Within this chunk, split into sentences
                sentences = split_into_sentences(chunk_text)
                if not sentences:
                    sentences = [(chunk_text, 0, len(chunk_text))]

                for sent_text, s_start, s_end in sentences:
                    if is_heading(sent_text):
                        continue

                    cleaned_claim_text = strip_emojis_and_bullets(sent_text)
                    if not cleaned_claim_text or is_heading(cleaned_claim_text):
                        continue

                    # Exact character span in the original response text
                    abs_sent_start = abs_chunk_start + s_start
                    abs_sent_end = abs_chunk_start + s_end

                    raw_claims.append(
                        Claim(
                            claim_id=f"claim_{claim_idx}",
                            text=cleaned_claim_text,
                            start_char=abs_sent_start,
                            end_char=abs_sent_end,
                        )
                    )
                    claim_idx += 1

        return self._sanitize_and_deduplicate(raw_claims, response)
