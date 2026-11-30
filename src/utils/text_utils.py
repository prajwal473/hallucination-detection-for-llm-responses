"""Text processing, fuzzy span alignment, and sentence boundary utilities."""

from __future__ import annotations

import difflib
import logging
import re
from typing import Any, List, Optional, Set, Tuple
import numpy as np

logger = logging.getLogger(__name__)

EMOJI_PATTERN = re.compile(
    r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0e\ufe0f\u200d\u2300-\u23ff\u2b50\u2b55\u2934\u2935\u25aa\u25ab\u25b6\u25c0\u25fb-\u25fe]"
)
BULLET_PREFIX_PATTERN = re.compile(
    r"^[\s\u2022\u2023\u25E6\u2043\u2219\*\-\+\·\▪\▫\–\—\>]+|^\s*(?:\d+[\.\)]|\([0-9]+\))\s*"
)

COMMON_STOPWORDS: Set[str] = {
    "the", "this", "that", "these", "those", "it", "they", "he", "she", "we", "you",
    "i", "a", "an", "in", "on", "at", "by", "for", "to", "from", "with", "as", "and",
    "or", "but", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "key", "dates", "date", "summary", "overview", "important", "notes"
}


def strip_markdown(text: str) -> str:
    """Strip markdown formatting (**, __, `, #, [text](url)) while retaining text content.

    Preserves the readable text while removing markup delimiters.
    """
    if not text:
        return ""
    t = text
    # 1. Replace markdown links [text](url) with text
    t = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", t)
    # 2. Strip bold and italics: **text**, __text__, *text*, _text_
    t = re.sub(r"(\*\*|__)(.*?)\1", r"\2", t)
    t = re.sub(r"(\*|_)(.*?)\1", r"\2", t)
    # 3. Strip inline code: `code`
    t = re.sub(r"`(.*?)`", r"\1", t)
    # 4. Strip heading markers: #, ##, etc.
    t = re.sub(r"^#{1,6}\s*", "", t)
    # 5. Remove any remaining stray markdown characters
    t = re.sub(r"[\*#`_]", "", t)
    return re.sub(r"\s+", " ", t).strip()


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


def clean_claim_text(text: str) -> str:
    """Convenience helper to strip markdown, emojis, and bullets from claim text."""
    # Strip markdown first so bold asterisks aren't partially eaten as bullets
    no_md = strip_markdown(text)
    return strip_emojis_and_bullets(no_md)


def extract_entities(text: str) -> Set[str]:
    """Extract capitalized words and numbers from text, excluding common stopwords."""
    if not text:
        return set()
    # Find words starting with an uppercase letter or number strings
    tokens = re.findall(r"\b(?:[A-Z][a-zA-Z0-9_\-]*|\d+)\b", text)
    entities: Set[str] = set()
    for tok in tokens:
        lower = tok.lower()
        if lower not in COMMON_STOPWORDS and len(lower) > 0:
            entities.add(lower)
    return entities


def extract_main_subject(question: str = "", response: str = "") -> Optional[str]:
    """Extract the primary subject entity from the first sentence or question.

    Prioritizes the first sentence of the response (e.g. bolded entity 'Mangalyaan')
    and falls back to key entities in the question.
    """
    # 1. Search response first sentence
    if response and response.strip():
        # Find first non-heading sentence / line
        lines = [line.strip() for line in response.splitlines() if line.strip() and not is_heading(line)]
        if lines:
            first_line = lines[0]
            # Check for bold entity in first sentence: e.g. **Mangalyaan (Mars Orbiter Mission)**
            bold_match = re.search(r"\*\*([^*]+)\*\*", first_line)
            if bold_match:
                cand = bold_match.group(1).strip()
                # Take head entity before parenthesized text: e.g. 'Mangalyaan'
                cand = re.sub(r"\s*\([^)]*\)", "", cand).strip()
                if cand:
                    return cand

            # Look before main verb: is, was, became, has been
            verb_match = re.search(
                r"\b(?:is|was|are|were|has\s+been|had\s+been|became|launched)\b",
                first_line,
                re.IGNORECASE,
            )
            if verb_match:
                subj_clause = first_line[:verb_match.start()].strip()
                subj_clean = clean_claim_text(subj_clause)
                # Strip leading possessive e.g. "India's Mangalyaan" -> "Mangalyaan"
                subj_clean = re.sub(r"^[\w']+\s*'\s*s\s+", "", subj_clean, flags=re.IGNORECASE).strip()
                subj_clean = re.sub(r"\s*\([^)]*\)", "", subj_clean).strip()
                # If there are capitalized entities, pick the main entity
                ents = [w for w in subj_clean.split() if w and (w[0].isupper() or w.isdigit())]
                if ents:
                    return " ".join(ents)
                if subj_clean and len(subj_clean.split()) <= 4:
                    return subj_clean

    # 2. Fallback to question
    if question and question.strip():
        q_clean = strip_markdown(question).strip()
        # Look for proper noun phrases in question excluding wh-question words
        q_tokens = re.findall(r"\b[A-Za-z0-9_\-]+\b", q_clean)
        q_cand = [
            tok for tok in q_tokens
            if tok.lower() not in COMMON_STOPWORDS and tok.lower() not in {
                "when", "where", "who", "whom", "what", "which", "how", "did", "happened", "happen",
                "happenned", "launch", "launched", "tell", "about", "is", "was", "are", "were"
            }
        ]
        if q_cand:
            # Join tokens (e.g. "chandrarayana 2" or "Arthur C Clarke")
            return " ".join(q_cand)
        # Fall back to cleaned question text
        clean_q = re.sub(r"[?!.,;:]", "", q_clean).strip()
        if clean_q:
            return clean_q

    return None


def compute_content_relevance(
    claim_text: str,
    snippet_text: str,
    embedder: Any,
) -> Tuple[float, float, float]:
    """Compute content-based relevance: cosine similarity between embeddings plus entity overlap.

    Returns:
        (total_score, cosine_similarity, entity_overlap)
    """
    clean_claim = clean_claim_text(claim_text)
    clean_snippet = snippet_text.strip()
    if not clean_claim or not clean_snippet:
        return (0.0, 0.0, 0.0)

    # 1. Cosine similarity
    try:
        embs = embedder.encode([clean_claim, clean_snippet])
        u, v = embs[0], embs[1]
        u_norm = float(np.linalg.norm(u))
        v_norm = float(np.linalg.norm(v))
        if u_norm > 0 and v_norm > 0:
            cos_sim = float(np.dot(u, v) / (u_norm * v_norm))
        else:
            cos_sim = 0.0
    except Exception as e:
        logger.warning("Embedder failure in compute_content_relevance: %s", e)
        cos_sim = 0.0

    # 2. Entity overlap (shared capitalized words and numbers)
    claim_ents = extract_entities(clean_claim)
    snip_ents = extract_entities(clean_snippet)
    if claim_ents:
        shared = claim_ents & snip_ents
        entity_overlap = float(len(shared) / len(claim_ents))
    else:
        entity_overlap = 0.0

    total_score = float(cos_sim + entity_overlap)
    return (total_score, cos_sim, entity_overlap)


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


def is_non_claim(text: str) -> bool:
    """Determine if text represents a non-claim (question, offer, conversational pleasantry)."""
    if not text or not text.strip():
        return True
    clean = text.strip()
    # 1. Any question ending with ?
    if clean.endswith("?"):
        return True
    # 2. Conversational offers, pleasantries, follow-ups
    non_claim_pattern = re.compile(
        r"^(?:"
        r"would you|do you (?:want|need|have|wish)|could you|can (?:i|you)|should (?:i|we)|"
        r"feel free to|let me know if|please let me know|hope this helps|i hope this helps|"
        r"thank you|thanks|you're welcome|happy to help|glad to help|my pleasure|"
        r"if you (?:have|need|want)|if you'd like|"
        r"here is|here are|below is|the following is"
        r")\b",
        re.IGNORECASE,
    )
    if non_claim_pattern.search(clean):
        return True
    return False


DATE_BULLET_PATTERN = re.compile(
    r"^(?:On\s+)?("
    r"(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})"
    r"|(?:\d{1,2}[–\-]\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})"
    r"|(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4})"
    r"|(?:\d{4})"
    r"):\s*(.+)$",
    re.IGNORECASE,
)


def rewrite_date_bullet(text: str) -> Tuple[str, bool]:
    """Rewrite date bullet '22 July 2019: X' as 'On 22 July 2019, X'."""
    m = DATE_BULLET_PATTERN.match(text.strip())
    if m:
        date_str = m.group(1).strip()
        rest = m.group(2).strip()
        return (f"On {date_str}, {rest}", True)
    return (text, False)


CALLOUT_PREFIX_PATTERN = re.compile(
    r"^(?:Important|Note|Notice|Warning|Caution|Disclaimer|Tip|FYI):\s*(.+)$",
    re.IGNORECASE,
)


def strip_callout_marker(text: str) -> str:
    """Strip attention callout markers ('Important:', 'Note:', etc.) from text."""
    m = CALLOUT_PREFIX_PATTERN.match(text.strip())
    if m:
        return m.group(1).strip()
    return text.strip()


def is_callout_label(label: str) -> bool:
    """Check if label is a callout heading rather than an entity attribute."""
    return bool(re.match(r"^(?:Important|Note|Notice|Warning|Caution|Disclaimer|Tip|FYI)$", label.strip(), re.IGNORECASE))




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
