"""Text processing, fuzzy span alignment, and sentence boundary utilities."""

from __future__ import annotations

import difflib
import re
from typing import List, Optional, Tuple

EMOJI_PATTERN = re.compile(
    r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0e\ufe0f\u200d\u2300-\u23ff\u2b50\u2b55\u2934\u2935\u25aa\u25ab\u25b6\u25c0\u25fb-\u25fe]"
)
BULLET_PREFIX_PATTERN = re.compile(
    r"^[\s\u2022\u2023\u25E6\u2043\u2219\*\-\+\·\▪\▫\–\—\>]+|^\s*(?:\d+[\.\)]|\([0-9]+\))\s*"
)


def strip_emojis_and_bullets(text: str) -> str:
    """Strip emojis, bullet characters, and leading list numbers from text."""
    if not text:
        return ""
    prev = None
    t = text
    while t != prev:
        prev = t
        t = EMOJI_PATTERN.sub("", t)
        t = BULLET_PREFIX_PATTERN.sub("", t)
        t = t.strip()
    return re.sub(r"\s+", " ", t).strip()


def is_heading(text: str) -> bool:
    """Determine if a text line/segment represents a heading or label rather than a claim."""
    if not text or not text.strip():
        return True
    clean = strip_emojis_and_bullets(text).strip()
    clean = re.sub(r"^#{1,6}\s*", "", clean).strip()
    clean = re.sub(r"^\*+|\*+$", "", clean).strip()
    clean = re.sub(r"^_+|_+$", "", clean).strip()

    if not clean:
        return True

    words = clean.split()
    # E.g. "Key dates:", "Summary:", "Overview:", "Important Notes:"
    if clean.endswith(":") and len(words) <= 6:
        return True

    # Markdown header without colon e.g. "## Key dates"
    if re.match(r"^#{1,6}\s+\S+", text.strip()) and len(words) <= 6:
        return True

    return False



def find_best_span(
    response: str,
    target: str,
    context_sentence: Optional[str] = None,
) -> Tuple[int, int]:
    """Find the exact [start_char, end_char) span in `response` that best matches `target`.

    Strategy:
    1. Exact verbatim substring match.
    2. Case-insensitive exact match.
    3. Normalized whitespace and punctuation match.
    4. Context sentence hint match.
    5. Sliding word window match from real word offsets with ratio >= 0.60.
    6. Fallback: Search for sentence in response with greatest word overlap.
    7. Safety fallback: first sentence or first non-empty span.
    """
    if not response or not response.strip():
        return (0, 0)

    target_clean = target.strip()
    if not target_clean:
        match = re.search(r"\S+", response)
        if match:
            return match.span()
        return (0, len(response))

    # 1. Exact verbatim match
    idx = response.find(target_clean)
    if idx != -1:
        return (idx, idx + len(target_clean))

    # 2. Case-insensitive exact match
    lower_resp = response.lower()
    lower_target = target_clean.lower()
    idx = lower_resp.find(lower_target)
    if idx != -1:
        return (idx, idx + len(target_clean))

    # 3. Normalized whitespace regex match
    escaped_tokens = [re.escape(tok) for tok in re.split(r"\s+", target_clean) if tok]
    if escaped_tokens:
        norm_pattern = r"\s+".join(escaped_tokens)
        match = re.search(norm_pattern, response, re.IGNORECASE)
        if match:
            return match.span()

    # 4. Context sentence hint match
    if context_sentence and context_sentence.strip():
        c_clean = context_sentence.strip()
        c_idx = response.find(c_clean)
        if c_idx != -1:
            return (c_idx, c_idx + len(c_clean))
        c_idx = lower_resp.find(c_clean.lower())
        if c_idx != -1:
            return (c_idx, c_idx + len(c_clean))

    # 5. Sliding window fuzzy matching using actual word boundary offsets in response
    word_matches = list(re.finditer(r"\S+", response))
    if word_matches:
        target_words = target_clean.split()
        n_target_words = len(target_words)
        best_ratio = 0.0
        best_span: Optional[Tuple[int, int]] = None

        # Allow window size to vary slightly around target length: [W-2, W+2]
        min_win = max(1, n_target_words - 2)
        max_win = min(len(word_matches), n_target_words + 2)

        for win_size in range(min_win, max_win + 1):
            for i in range(len(word_matches) - win_size + 1):
                start_offset = word_matches[i].start()
                end_offset = word_matches[i + win_size - 1].end()

                if 0 <= start_offset < end_offset <= len(response):
                    cand_str = response[start_offset:end_offset]
                    ratio = difflib.SequenceMatcher(
                        None, target_clean.lower(), cand_str.lower()
                    ).ratio()

                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_span = (start_offset, end_offset)

        # Only accept if fuzzy similarity meets the stricter >= 0.60 threshold
        if best_ratio >= 0.60 and best_span is not None:
            return best_span

    # 6. Fallback: Search for sentence in response with greatest keyword overlap
    target_keywords = set(re.findall(r"\w+", target_clean.lower()))
    sentences = split_into_sentences(response)
    best_sentence_match = None
    max_overlap = -1

    for sent_text, s_start, s_end in sentences:
        sent_keywords = set(re.findall(r"\w+", sent_text.lower()))
        overlap = len(target_keywords & sent_keywords)
        if overlap > max_overlap:
            max_overlap = overlap
            best_sentence_match = (s_start, s_end)

    if best_sentence_match and max_overlap > 0:
        return best_sentence_match

    # 7. Guaranteed safe boundary fallback: first sentence or first slice
    if sentences:
        return (sentences[0][1], sentences[0][2])

    match = re.search(r"\S+", response)
    if match:
        return (match.start(), len(response))

    return (0, len(response))


def split_into_sentences(text: str) -> List[Tuple[str, int, int]]:
    """Split text into sentences with precise [start_char, end_char) offsets.

    Handles abbreviations, decimal numbers (3.14), and treats closing punctuation
    such as quotes (curly and straight) and brackets as part of the preceding sentence.

    Returns:
        List of tuples: (sentence_text, start_offset, end_offset)
    """
    if not text or not text.strip():
        return []

    # Common abbreviations that should NOT trigger a sentence break (note: 'no' removed)
    abbrevs = {
        "dr", "mr", "mrs", "ms", "prof", "sr", "jr",
        "e.g", "i.e", "etc", "vs", "al", "fig",
        "u.s", "u.k", "u.s.a", "e.u", "st", "ave"
    }

    # Match sentence terminators . ! ? followed by optional quotes/brackets, then whitespace or end-of-string
    # Includes curly quotes: ”, ’, », « and brackets: ), ], }
    terminator_pattern = re.compile(
        r"([.!?]+)([\"\'”’»«\)\]\}]*)(?=\s|$)",
        re.DOTALL
    )

    sentences: List[Tuple[str, int, int]] = []
    start = 0
    length = len(text)

    while start < length and text[start].isspace():
        start += 1

    current_pos = start

    while current_pos < length:
        match = terminator_pattern.search(text, current_pos)
        if not match:
            remainder = text[start:].strip()
            if remainder:
                s_start = text.find(remainder, start)
                s_end = s_start + len(remainder)
                sentences.append((remainder, s_start, s_end))
            break

        punct_start, punct_end = match.span(1)
        closing_punct_end = match.end(2)

        # Decimal numbers (e.g. 3.14)
        if text[punct_start] == ".":
            if punct_start > 0 and text[punct_start - 1].isdigit():
                if punct_start + 1 < length and text[punct_start + 1].isdigit():
                    current_pos = punct_end
                    continue

        # Abbreviations and single-letter initials (e.g. "Arthur C. Clarke", "J. K. Rowling")
        preceding_text = text[start:punct_start].strip()
        last_word_match = re.search(r"([A-Za-z.]+)\Z", preceding_text)
        if last_word_match:
            raw_last_word = last_word_match.group(1).rstrip(".")
            last_word = raw_last_word.lower()
            if last_word in abbrevs:
                current_pos = closing_punct_end
                continue
            if text[punct_start] == "." and len(raw_last_word) == 1 and raw_last_word.isalpha():
                if text[closing_punct_end:].strip():
                    current_pos = closing_punct_end
                    continue

        # Sentence end includes closing quotes/brackets
        s_end_cand = closing_punct_end
        cand_sent = text[start:s_end_cand].strip()
        if cand_sent:
            s_start = text.find(cand_sent, start)
            s_end = s_start + len(cand_sent)
            sentences.append((cand_sent, s_start, s_end))

        # Advance start past any trailing whitespace
        start = s_end_cand
        while start < length and text[start].isspace():
            start += 1
        current_pos = start

    return sentences
