"""Rule-based sentence-level claim extractor."""

from __future__ import annotations

import re
from typing import List
from src.claim_extraction.base import BaseClaimExtractor
from src.models import Claim
from src.utils.text_utils import (
    clean_claim_text,
    extract_main_subject,
    is_callout_label,
    is_heading,
    is_non_claim,
    rewrite_date_bullet,
    split_into_sentences,
    strip_callout_marker,
)


class RuleClaimExtractor(BaseClaimExtractor):
    """Rule-based extractor that segments responses into sentence/bullet claims with exact offsets."""

    def __init__(self, max_claims: int = 20) -> None:
        super().__init__(max_claims=max_claims)

    def extract(self, question: str, response: str) -> List[Claim]:
        """Extract claims by splitting on newlines and bullet markers, cleaning text while preserving spans."""
        if not response or not response.strip():
            return []

        # Extract main subject entity from first sentence or question for decontextualizing bullet claims
        subject = extract_main_subject(question=question, response=response)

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
                    if is_heading(sent_text) or is_non_claim(sent_text):
                        continue

                    # Strip markdown (**, __, `, #, links) and bullets/emojis from claim text
                    cleaned_claim_text = clean_claim_text(sent_text)
                    if not cleaned_claim_text or is_heading(cleaned_claim_text) or is_non_claim(cleaned_claim_text):
                        continue

                    # Exact character span in the original response text (preserving full markdown / bullet span)
                    abs_sent_start = abs_chunk_start + s_start
                    abs_sent_end = abs_chunk_start + s_end

                    # 1. Attention callout markers: e.g. "Important: Although the Vikram lander..."
                    # Do not treat "Important:" as a label. Strip it so the assertion stands on its own.
                    cleaned_claim_text = strip_callout_marker(cleaned_claim_text)

                    # 2. Date bullet rewrite: rewrite "22 July 2019: X" as "On 22 July 2019, X"
                    rewritten_date, is_date = rewrite_date_bullet(cleaned_claim_text)
                    decontextualized = cleaned_claim_text

                    if is_date:
                        # If date rewritten, avoid repeated subject
                        if subject and subject.lower() not in rewritten_date.lower():
                            m_date = re.match(r"^(On\s+[^,]+,\s*)(.+)$", rewritten_date, re.IGNORECASE)
                            if m_date:
                                prefix = m_date.group(1)
                                rest = m_date.group(2)
                                if re.match(r"^(?:successfully|entered|reached|orbited|attempted|completed|began|started|ended)\b", rest, re.IGNORECASE):
                                    rest_cased = rest[0].lower() + rest[1:] if len(rest) > 1 and rest[0].isupper() and rest[1].islower() else rest
                                    decontextualized = f"{prefix}{subject} {rest_cased}"
                                else:
                                    decontextualized = rewritten_date
                            else:
                                decontextualized = rewritten_date
                        else:
                            decontextualized = rewritten_date
                    else:
                        # 3. General "Label: value" bullet
                        label_match = re.match(r"^([A-Za-z0-9\s\(\)\-]{1,50}):\s*(.+)$", cleaned_claim_text)
                        if label_match and not is_callout_label(label_match.group(1)):
                            label = label_match.group(1).strip()
                            val = label_match.group(2).strip()
                            # Avoid repeated subject: if val already contains subject, do NOT prepend subject again!
                            if subject and subject.lower() in val.lower():
                                decontextualized = val
                            elif subject:
                                label_cased = label.lower() if len(label.split()) == 1 else label
                                decontextualized = f"{subject} {label_cased}: {val}"

                    raw_claims.append(
                        Claim(
                            claim_id=f"claim_{claim_idx}",
                            text=cleaned_claim_text,
                            decontextualized_text=decontextualized,
                            start_char=abs_sent_start,
                            end_char=abs_sent_end,
                        )
                    )
                    claim_idx += 1

        return self._sanitize_and_deduplicate(raw_claims, response)
