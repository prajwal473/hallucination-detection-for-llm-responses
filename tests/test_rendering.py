"""Unit tests for text span rendering and segmentation."""

from src.rendering import render_segments


def test_render_segments_empty_text():
    segments = render_segments(
        text="",
        hallucinated_spans=[(0, 5)],
        supported_spans=[],
        unverifiable_spans=[],
    )
    assert segments == []
    assert "".join(t for t, _ in segments) == ""


def test_render_segments_no_spans():
    text = "The quick brown fox jumps over the lazy dog."
    segments = render_segments(
        text=text,
        hallucinated_spans=[],
        supported_spans=[],
        unverifiable_spans=[],
    )
    assert len(segments) == 1
    assert segments[0] == (text, "unlabeled")
    assert "".join(t for t, _ in segments) == text


def test_render_segments_spans_at_start_and_end():
    text = "START of the sentence and END"
    # "START" is [0, 5], "END" is [26, 29]
    segments = render_segments(
        text=text,
        hallucinated_spans=[(26, 29)],
        supported_spans=[(0, 5)],
        unverifiable_spans=[],
    )
    assert len(segments) == 3
    assert segments[0] == ("START", "supported")
    assert segments[1] == (" of the sentence and ", "unlabeled")
    assert segments[2] == ("END", "hallucinated")
    assert "".join(t for t, _ in segments) == text


def test_render_segments_adjacent_spans():
    text = "SupportedPartHallucinatedPartUnverifiablePart"
    s_end = len("SupportedPart")
    h_end = s_end + len("HallucinatedPart")
    u_end = h_end + len("UnverifiablePart")

    segments = render_segments(
        text=text,
        hallucinated_spans=[(s_end, h_end)],
        supported_spans=[(0, s_end)],
        unverifiable_spans=[(h_end, u_end)],
    )
    assert len(segments) == 3
    assert segments[0] == ("SupportedPart", "supported")
    assert segments[1] == ("HallucinatedPart", "hallucinated")
    assert segments[2] == ("UnverifiablePart", "unverifiable")
    assert "".join(t for t, _ in segments) == text


def test_render_segments_overlap_priority():
    text = "Overlapping content test"
    # Claim 1: [0, 11] Supported ("Overlapping")
    # Claim 2: [5, 19] Hallucinated ("apping content")
    # Priority: Hallucinated (3) > Supported (1)
    # [0, 5]: Supported ("Overl")
    # [5, 19]: Hallucinated ("apping content")
    # [19, 24]: Unlabeled (" test")
    segments = render_segments(
        text=text,
        hallucinated_spans=[(5, 19)],
        supported_spans=[(0, 11)],
        unverifiable_spans=[],
    )
    assert len(segments) == 3
    assert segments[0] == ("Overl", "supported")
    assert segments[1] == ("apping content", "hallucinated")
    assert segments[2] == (" test", "unlabeled")
    assert "".join(t for t, _ in segments) == text


def test_render_segments_unicode_and_emojis():
    text = "Café au lait ☕ with crêpe 🥞 delicious!"
    # Highlight "☕ with" and "crêpe 🥞"
    s1 = text.find("☕")
    e1 = s1 + len("☕ with")
    s2 = text.find("crêpe")
    e2 = s2 + len("crêpe 🥞")

    segments = render_segments(
        text=text,
        hallucinated_spans=[(s2, e2)],
        supported_spans=[(s1, e1)],
        unverifiable_spans=[],
    )
    assert "".join(t for t, _ in segments) == text
    assert any(label == "supported" and "☕" in seg for seg, label in segments)
    assert any(label == "hallucinated" and "🥞" in seg for seg, label in segments)


def test_render_segments_exact_round_trip_arbitrary_slices():
    text = "First paragraph.\n\nSecond paragraph with multiple sentences. Third part!"
    segments = render_segments(
        text=text,
        hallucinated_spans=[(6, 16), (40, 55)],
        supported_spans=[(0, 5), (25, 35)],
        unverifiable_spans=[(17, 24)],
    )
    assert "".join(t for t, _ in segments) == text
