"""Text rendering utilities for highlighting hallucinated, supported, and unverifiable spans."""

from __future__ import annotations

from typing import List, Tuple


def render_segments(
    text: str,
    hallucinated_spans: List[Tuple[int, int]],
    supported_spans: List[Tuple[int, int]],
    unverifiable_spans: List[Tuple[int, int]],
) -> List[Tuple[str, str]]:
    """Segment full text into labeled slices for terminal or HTML rendering.

    Labels assigned:
        - "hallucinated": Contradicted / hallucinated content
        - "unverifiable": Content without sufficient evidence
        - "supported": Confirmed factual content
        - "unlabeled": Neutral or non-claim background text

    Priority on overlap: hallucinated > unverifiable > supported > unlabeled.

    Guarantees:
        `"".join(segment_text for segment_text, _ in segments) == text`

    Args:
        text: Original response text string.
        hallucinated_spans: Character intervals [start, end) flagged as hallucinated.
        supported_spans: Character intervals [start, end) confirmed supported.
        unverifiable_spans: Character intervals [start, end) flagged unverifiable.

    Returns:
        List of (segment_text, label) tuples in strict reading order.
    """
    if not text:
        return []

    n = len(text)
    # Priority: 0=unlabeled, 1=supported, 2=unverifiable, 3=hallucinated
    priority = [0] * n

    for start, end in supported_spans:
        s = max(0, min(start, n))
        e = max(0, min(end, n))
        for i in range(s, e):
            if priority[i] < 1:
                priority[i] = 1

    for start, end in unverifiable_spans:
        s = max(0, min(start, n))
        e = max(0, min(end, n))
        for i in range(s, e):
            if priority[i] < 2:
                priority[i] = 2

    for start, end in hallucinated_spans:
        s = max(0, min(start, n))
        e = max(0, min(end, n))
        for i in range(s, e):
            priority[i] = 3

    label_map = {
        0: "unlabeled",
        1: "supported",
        2: "unverifiable",
        3: "hallucinated",
    }

    segments: List[Tuple[str, str]] = []
    cur_label = label_map[priority[0]]
    cur_start = 0

    for i in range(1, n):
        lbl = label_map[priority[i]]
        if lbl != cur_label:
            segments.append((text[cur_start:i], cur_label))
            cur_label = lbl
            cur_start = i

    segments.append((text[cur_start:n], cur_label))
    return segments
