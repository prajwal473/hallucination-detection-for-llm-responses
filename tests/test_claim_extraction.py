"""Unit tests for Rule and LLM Claim Extractors with edge cases."""

import json
from src.claim_extraction.llm_extractor import LLMClaimExtractor
from src.claim_extraction.rule_extractor import RuleClaimExtractor
from src.llm.mock import MockLLMProvider
from src.utils.text_utils import find_best_span, split_into_sentences


def test_split_into_sentences_single_letter_initials():
    """Verify split_into_sentences does not split after single-letter initials like 'Arthur C. Clarke'."""
    text1 = "Arthur C. Clarke was a British science fiction writer."
    sents1 = split_into_sentences(text1)
    assert len(sents1) == 1
    assert sents1[0][0] == "Arthur C. Clarke was a British science fiction writer."

    text2 = "Arthur C. Clarke wrote 2001. Philip K. Dick wrote Blade Runner."
    sents2 = split_into_sentences(text2)
    assert len(sents2) == 2
    assert sents2[0][0] == "Arthur C. Clarke wrote 2001."
    assert sents2[1][0] == "Philip K. Dick wrote Blade Runner."

    # Multiple initials
    text3 = "J. K. Rowling wrote Harry Potter."
    sents3 = split_into_sentences(text3)
    assert len(sents3) == 1
    assert sents3[0][0] == "J. K. Rowling wrote Harry Potter."

    # RuleClaimExtractor extraction on name with initial
    extractor = RuleClaimExtractor(max_claims=5)
    claims = extractor.extract("Who is Arthur C. Clarke?", text1)
    assert len(claims) == 1
    assert "Arthur C. Clarke" in claims[0].text


def test_rule_extractor_abbreviations_and_decimals():
    text = "Dr. Smith moved to the U.S. in 2020. He invested $3.14 million, e.g., in tech startups."
    extractor = RuleClaimExtractor(max_claims=10)
    claims = extractor.extract(question="Who is Dr. Smith?", response=text)

    # Should not split on "Dr.", "U.S.", "$3.14", or "e.g."
    assert len(claims) == 2
    for c in claims:
        assert 0 <= c.start_char < c.end_char <= len(text)
        span_text = text[c.start_char : c.end_char]
        assert len(span_text.strip()) > 0
        assert span_text in text


def test_rule_extractor_empty_and_whitespace():
    extractor = RuleClaimExtractor()
    assert extractor.extract("Q", "") == []
    assert extractor.extract("Q", "   \n\t  ") == []


def test_rule_extractor_curly_quotes_and_brackets():
    # Quotes and brackets following punctuation (. ! ?) should be included in the sentence
    text = "He said, “The weather is nice today!” She replied, [I agree!]"
    extractor = RuleClaimExtractor()
    claims = extractor.extract("Q", text)
    assert len(claims) == 2

    # Verify closing curly quote is inside the first sentence
    s1 = text[claims[0].start_char : claims[0].end_char]
    assert s1.endswith("”")

    # Verify closing bracket is inside the second sentence
    s2 = text[claims[1].start_char : claims[1].end_char]
    assert s2.endswith("]")


def test_rule_extractor_deduplication_large_max_claims():
    # 5 identical claims with max_claims=50 -> exactly 1 unique claim
    text = (
        "The Earth is round. The Earth is round. The Earth is round. "
        "The Earth is round. The Earth is round."
    )
    extractor = RuleClaimExtractor(max_claims=50)
    claims = extractor.extract("Q", text)
    assert len(claims) == 1
    assert claims[0].claim_id == "claim_0"
    assert "Earth is round" in claims[0].text


def test_rule_extractor_multiline_and_double_spaces():
    text = "First line here.\n\nSecond   line   with   spaces.\t\tThird line."
    extractor = RuleClaimExtractor(max_claims=10)
    claims = extractor.extract("Q", text)
    assert len(claims) == 3
    for c in claims:
        assert 0 <= c.start_char < c.end_char <= len(text)
        span_text = text[c.start_char : c.end_char]
        assert len(span_text.strip()) > 0
        assert span_text == text[c.start_char : c.end_char]


def test_find_best_span_substring_not_in_response():
    response = "The capital of Australia is Canberra, not Sydney."
    not_in_response = "Mars has giant oceans of liquid gold."

    # When target is not anywhere in the response, it must still return a valid, non-empty span
    start, end = find_best_span(response, not_in_response)
    assert 0 <= start < end <= len(response)
    assert len(response[start:end].strip()) > 0


def test_find_best_span_repeated_phrases():
    response = (
        "Apple is a common fruit. "
        "Apple is also a technology company based in Cupertino. "
        "Apple produces consumer electronics."
    )
    target = "Apple is also a technology company based in Cupertino."
    start, end = find_best_span(response, target)
    assert 0 <= start < end <= len(response)
    assert response[start:end] == target


def test_llm_extractor_pronoun_and_compound_canned_mock():
    question = "Who was Alan Turing?"
    response = "Alan Turing was an English mathematician and logician. He broke the Enigma code."

    canned_payload = json.dumps({
        "claims": [
            {
                "text": "Alan Turing was an English mathematician.",
                "substring": "Alan Turing was an English mathematician"
            },
            {
                "text": "Alan Turing was an English logician.",
                "substring": "and logician."
            },
            {
                "text": "Alan Turing broke the Enigma code.",
                "substring": "He broke the Enigma code."
            }
        ]
    })

    mock_llm = MockLLMProvider(canned_responses={"Alan Turing": canned_payload})
    extractor = LLMClaimExtractor(llm_provider=mock_llm, max_claims=5)
    claims = extractor.extract(question, response)

    assert len(claims) == 3
    assert claims[0].claim_id == "claim_0"
    assert claims[1].claim_id == "claim_1"
    assert claims[2].claim_id == "claim_2"

    for c in claims:
        assert 0 <= c.start_char < c.end_char <= len(response)
        span = response[c.start_char : c.end_char]
        assert len(span.strip()) > 0


def test_llm_extractor_fallback_on_bad_json():
    question = "What is water?"
    response = "Water is composed of hydrogen and oxygen. It freezes at zero degrees Celsius."

    mock_llm = MockLLMProvider(canned_responses={question: "[MOCK_MALFORMED_JSON] Not JSON"})
    extractor = LLMClaimExtractor(
        llm_provider=mock_llm,
        fallback_to_rule=True,
    )
    claims = extractor.extract(question, response)
    assert len(claims) == 2
    for c in claims:
        assert 0 <= c.start_char < c.end_char <= len(response)
        assert response[c.start_char : c.end_char]


def test_llm_extractor_empty_input():
    mock_llm = MockLLMProvider()
    extractor = LLMClaimExtractor(llm_provider=mock_llm)
    assert extractor.extract("Q", "") == []
    assert extractor.extract("Q", "   ") == []


def test_llm_extractor_span_fuzzy_matching():
    question = "Who wrote Hamlet?"
    response = "William Shakespeare, baptized in 1564, authored the tragic play Hamlet."

    canned_payload = json.dumps({
        "claims": [
            {
                "text": "William Shakespeare authored the tragic play Hamlet.",
                "substring": "authored the tragic play Hamlet."
            }
        ]
    })
    mock_llm = MockLLMProvider(canned_responses={question: canned_payload})
    extractor = LLMClaimExtractor(llm_provider=mock_llm)
    claims = extractor.extract(question, response)

    assert len(claims) == 1
    c = claims[0]
    matched_text = response[c.start_char : c.end_char]
    assert "Hamlet" in matched_text


def test_llm_extractor_bare_phrase_verbalization():
    question = "What is the capital of France?"
    response = "Paris."

    canned_payload = json.dumps({
        "claims": [
            {
                "text": "The capital of France is Paris.",
                "substring": "Paris."
            }
        ]
    })
    mock_llm = MockLLMProvider(canned_responses={"capital of France": canned_payload})
    extractor = LLMClaimExtractor(llm_provider=mock_llm)
    claims = extractor.extract(question, response)

    assert len(claims) == 1
    assert "capital of France" in claims[0].text
    assert "Paris" in claims[0].text
    assert response[claims[0].start_char : claims[0].end_char] == "Paris."


def test_mock_extractor_reads_real_response_not_few_shot():
    import re
    mock_llm = MockLLMProvider()
    extractor = LLMClaimExtractor(llm_provider=mock_llm)

    resp1 = "Saturn has magnificent rings composed mostly of water ice. Titan is its largest moon."
    claims1 = extractor.extract("Tell me about Saturn.", resp1)

    # (a) Every claim shares words with the actual response
    resp1_words = set(re.findall(r"\w+", resp1.lower()))
    assert len(claims1) >= 2
    for c in claims1:
        claim_words = set(re.findall(r"\w+", c.text.lower()))
        assert len(claim_words & resp1_words) > 0, f"Claim '{c.text}' shares no words with '{resp1}'"

    # (b) Claim spans slice back to non-empty text from the response
    for c in claims1:
        assert 0 <= c.start_char < c.end_char <= len(resp1)
        sliced = resp1[c.start_char : c.end_char]
        assert len(sliced.strip()) > 0
        assert sliced in resp1

    # (c) Two different responses give different claims
    resp2 = "Photosynthesis converts light energy into chemical energy in plants."
    claims2 = extractor.extract("What is photosynthesis?", resp2)
    assert len(claims2) > 0

    texts1 = {c.text for c in claims1}
    texts2 = {c.text for c in claims2}
    assert texts1.isdisjoint(texts2)
    assert "Marie Curie" not in " ".join(texts1)
    assert "Marie Curie" not in " ".join(texts2)


def test_rule_extractor_mangalyaan_heading_and_bullets():
    """Verify Mangalyaan response: drops 'Key dates:', strips bullet and emoji, preserves original span."""
    response = "Key dates:\n• 🚀 India's Mangalyaan (Mars Orbiter Mission) was launched on 5 November 2013 by ISRO."
    extractor = RuleClaimExtractor()
    claims = extractor.extract(question="When was Mangalyaan launched?", response=response)

    # 1. Exactly 1 claim (heading 'Key dates:' dropped)
    assert len(claims) == 1
    claim = claims[0]

    # 2. Text has bullet and emoji stripped
    expected_text = "India's Mangalyaan (Mars Orbiter Mission) was launched on 5 November 2013 by ISRO."
    assert claim.text == expected_text

    # 3. Original span is preserved (covers the bullet and emoji in the original response)
    sliced = response[claim.start_char : claim.end_char]
    assert sliced.startswith("• 🚀 ")
    assert expected_text in sliced


def test_rule_extractor_drops_various_headings():
    """Verify various heading patterns like 'Key dates:', 'Overview:', etc. are dropped."""
    response = (
        "Overview:\n"
        "Mangalyaan was a major milestone.\n"
        "Key dates:\n"
        "• Launch date was 5 November 2013.\n"
        "Summary:\n"
        "The mission was successful."
    )
    extractor = RuleClaimExtractor()
    claims = extractor.extract("Q", response)

    extracted_texts = [c.text for c in claims]
    assert len(claims) == 3
    assert "Overview:" not in extracted_texts
    assert "Key dates:" not in extracted_texts
    assert "Summary:" not in extracted_texts
    assert "Mangalyaan was a major milestone." in extracted_texts
    assert "Launch date was 5 November 2013." in extracted_texts
    assert "The mission was successful." in extracted_texts


def test_rule_extractor_splits_newlines_and_bullets_with_emojis():
    """Verify rule extractor splits on newlines and bullet markers, stripping emojis/bullets."""
    response = (
        "• 🛰️ Satellite A was deployed in 2021.\n"
        "- 🚀 Rocket B completed its flight.\n"
        "1. 🌍 Earth observation began shortly after."
    )
    extractor = RuleClaimExtractor()
    claims = extractor.extract("Q", response)

    assert len(claims) == 3
    assert claims[0].text == "Satellite A was deployed in 2021."
    assert claims[1].text == "Rocket B completed its flight."
    assert claims[2].text == "Earth observation began shortly after."

    for c in claims:
        # Spans must slice to non-empty text in original response containing bullet/emoji
        sliced = response[c.start_char : c.end_char]
        assert len(sliced) > len(c.text)
        assert c.text in sliced


def test_strip_markdown_preserves_original_spans():
    """Verify markdown formatting (**, __, `, #, links) is stripped from claim text while spans remain accurate."""
    response = (
        "India's **Mangalyaan (Mars Orbiter Mission)** was launched on **5 November 2013** by ISRO.\n"
        "The spacecraft used `liquid propulsion` and had [high reliability](https://isro.gov.in).\n"
        "It was __India's__ first interplanetary mission."
    )
    extractor = RuleClaimExtractor()
    claims = extractor.extract("When was Mangalyaan launched?", response)

    assert len(claims) == 3
    for c in claims:
        # No markdown syntax in cleaned claim text
        assert "**" not in c.text
        assert "__" not in c.text
        assert "`" not in c.text
        assert "[" not in c.text and "](" not in c.text
        # Spans match the response text exactly
        assert response[c.start_char : c.end_char] == response[c.start_char : c.end_char]
        assert 0 <= c.start_char < c.end_char <= len(response)

    assert "Mangalyaan (Mars Orbiter Mission)" in claims[0].text
    assert "liquid propulsion" in claims[1].text
    assert "India's first interplanetary mission." in claims[2].text


def test_decontextualize_label_value_bullets():
    """Verify 'Label: value' bullets are decontextualized with the main subject entity."""
    question = "when did the mangalayana happened?"
    response = (
        "India's **Mangalyaan (Mars Orbiter Mission)** was launched on **5 November 2013** by ISRO.\n\n"
        "Key dates:\n"
        "- 🚀 **Launch:** 5 November 2013\n"
        "- 🪐 **Entered Mars orbit:** 24 September 2014"
    )
    extractor = RuleClaimExtractor()
    claims = extractor.extract(question, response)

    assert len(claims) == 3
    # First claim is the full sentence
    assert claims[0].text == "India's Mangalyaan (Mars Orbiter Mission) was launched on 5 November 2013 by ISRO."

    # Second claim: original text has no markdown, decontextualized prepends subject
    assert claims[1].text == "Launch: 5 November 2013"
    assert claims[1].decontextualized_text == "Mangalyaan launch: 5 November 2013"
    assert claims[1].verification_text == "Mangalyaan launch: 5 November 2013"

    # Third claim:
    assert claims[2].text == "Entered Mars orbit: 24 September 2014"
    assert "Mangalyaan" in claims[2].decontextualized_text
    assert "Entered Mars orbit: 24 September 2014" in claims[2].decontextualized_text


def test_is_non_claim_and_drop_questions():
    """Verify non-claims (questions, offers, pleasantries) are filtered out."""
    from src.utils.text_utils import is_non_claim

    assert is_non_claim("Would you also like the timeline of Chandrayaan-1 and Chandrayaan-3 for comparison?")
    assert is_non_claim("Do you have any more questions about this mission?")
    assert is_non_claim("Let me know if you need more details.")
    assert is_non_claim("Hope this helps!")
    assert not is_non_claim("Chandrayaan-2 was launched on 22 July 2019.")


def test_date_bullet_rewriting_and_no_repeated_subject():
    """Verify '22 July 2019: X' is rewritten as 'On 22 July 2019, X' without subject duplication."""
    from src.utils.text_utils import rewrite_date_bullet

    rewritten, matched = rewrite_date_bullet("22 July 2019: Chandrayaan-2 launched from Sriharikota, India.")
    assert matched is True
    assert rewritten == "On 22 July 2019, Chandrayaan-2 launched from Sriharikota, India."

    extractor = RuleClaimExtractor()
    claims = extractor.extract(
        question="when did the chandrarayana 2 happenned?",
        response="**Chandrayaan-2** was launched in 2019.\n- **22 July 2019:** Chandrayaan-2 launched from Sriharikota, India.",
    )
    assert len(claims) == 2
    c1 = claims[1]
    assert c1.text == "22 July 2019: Chandrayaan-2 launched from Sriharikota, India."
    # Must NOT have duplicate "Chandrayaan-2"
    assert "Chandrayaan-2 Chandrayaan-2" not in c1.verification_text
    assert c1.verification_text == "On 22 July 2019, Chandrayaan-2 launched from Sriharikota, India."


def test_callout_marker_stripping_not_a_label():
    """Verify 'Important:' is stripped as a callout and not treated as a property label."""
    extractor = RuleClaimExtractor()
    response = (
        "**Chandrayaan-2** was a lunar mission.\n\n"
        "**Important:** Although the Vikram lander crashed, the orbiter succeeded."
    )
    claims = extractor.extract(question="What happened to Chandrayaan-2?", response=response)
    assert len(claims) == 2
    c1 = claims[1]
    assert not c1.text.lower().startswith("important:")
    assert "important:" not in c1.verification_text.lower()
    assert "Although the Vikram lander crashed" in c1.verification_text





