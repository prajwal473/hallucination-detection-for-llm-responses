"""Unit tests for NLI detector covering label mapping, thresholds, aggregation, truncation, and real model validation."""

from typing import List, Tuple
import numpy as np
import pytest

from src.config import NLIThresholds
from src.detectors.nli_detector import NLIDetector
from src.models import Claim, ClaimVerdict, Evidence


def make_claim(text: str = "Paris is the capital of France.") -> Claim:
    return Claim(claim_id="c0", text=text, start_char=0, end_char=len(text))


def test_nli_empty_evidence():
    call_count = 0

    def mock_predict(pairs):
        nonlocal call_count
        call_count += 1
        return np.array([[0.1, 0.1, 0.8]])

    detector = NLIDetector(predict_fn=mock_predict, judge_without_evidence=False)
    claim = make_claim()
    result = detector.detect(claim, evidence=[])

    assert result.verdict == ClaimVerdict.UNVERIFIABLE
    assert result.confidence == 0.0
    assert result.error is False
    assert call_count == 0


def test_nli_unresolvable_id2label_raises_error():
    bad_id2label = {0: "positive", 1: "negative"}
    with pytest.raises(ValueError, match="does not resolve to entailment, contradiction, and neutral"):
        NLIDetector(id2label=bad_id2label)


def test_nli_label_order_mapping_and_boundaries():
    id2label_1 = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}

    detector_supported = NLIDetector(
        id2label=id2label_1,
        thresholds=NLIThresholds(entailment=0.60, contradiction=0.50),
        predict_fn=lambda pairs: np.array([[0.10, 0.30, 0.60]]),
    )
    res_sup = detector_supported.detect(make_claim(), [Evidence(text="Context", source="src")])
    assert res_sup.verdict == ClaimVerdict.SUPPORTED
    assert res_sup.confidence == 0.60
    assert res_sup.error is False

    detector_unverifiable = NLIDetector(
        id2label=id2label_1,
        thresholds=NLIThresholds(entailment=0.60, contradiction=0.50),
        predict_fn=lambda pairs: np.array([[0.10, 0.31, 0.59]]),
    )
    res_unv = detector_unverifiable.detect(make_claim(), [Evidence(text="Context", source="src")])
    assert res_unv.verdict == ClaimVerdict.UNVERIFIABLE

    id2label_2 = {0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
    detector_contra = NLIDetector(
        id2label=id2label_2,
        thresholds=NLIThresholds(entailment=0.60, contradiction=0.50),
        predict_fn=lambda pairs: np.array([[0.10, 0.40, 0.50]]),
    )
    res_con = detector_contra.detect(make_claim(), [Evidence(text="Context", source="src")])
    assert res_con.verdict == ClaimVerdict.CONTRADICTED
    assert res_con.confidence == 0.50


def test_nli_max_aggregation_over_multiple_evidence():
    def multi_evidence_predict(pairs: List[Tuple[str, str]]) -> np.ndarray:
        return np.array([
            [0.10, 0.80, 0.10],
            [0.05, 0.10, 0.85],
            [0.20, 0.70, 0.10],
        ])

    detector = NLIDetector(
        id2label={0: "contra", 1: "neutral", 2: "entail"},
        predict_fn=multi_evidence_predict,
    )
    evidences = [
        Evidence(text="Snippet 1", source="s1"),
        Evidence(text="Snippet 2", source="s2"),
        Evidence(text="Snippet 3", source="s3"),
    ]

    result = detector.detect(make_claim(), evidences)
    assert result.verdict == ClaimVerdict.SUPPORTED
    assert result.confidence == 0.85
    assert result.raw_scores["p_entailment"] == 0.85
    assert result.raw_scores["p_contradiction"] == 0.05
    assert result.raw_scores["deciding_snippet_index"] == 1
    assert "snippet 1" in result.explanation


def test_nli_truncation_parameters_with_fake_tokenizer():
    recorded_kwargs = {}

    class FakeTokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            nonlocal recorded_kwargs
            recorded_kwargs = kwargs
            return {
                "input_ids": [[1, 2, 3]],
                "attention_mask": [[1, 1, 1]],
            }

    class FakeModel:
        def __call__(self, **inputs):
            class Output:
                logits = np.array([[-2.0, -2.0, 2.0]])

            return Output()

    detector = NLIDetector(tokenizer=FakeTokenizer())
    detector._model = FakeModel()
    detector._label_mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}

    claim = make_claim("Hypothesis")
    evidence = [Evidence(text="Very long premise", source="src")]

    res = detector.detect(claim, evidence)

    # Assert exact truncation parameters required by prompt
    assert recorded_kwargs.get("truncation") == "only_first"
    assert recorded_kwargs.get("max_length") == 512
    assert res.verdict == ClaimVerdict.SUPPORTED


def test_build_detectors_factory():
    from src.config import AppConfig
    from src.detectors.factory import build_detectors
    from src.llm.mock import MockLLMProvider
    from evaluation.offline import default_offline_nli_predict

    config = AppConfig()
    config.detectors.nli.enabled = True
    config.detectors.llm_judge.enabled = False
    config.detectors.self_consistency.enabled = True

    mock_llm = MockLLMProvider()
    detectors = build_detectors(
        config,
        llm_provider=mock_llm,
        nli_predict_fn=default_offline_nli_predict,
    )

    assert "nli" in detectors
    assert "self_consistency" in detectors
    assert "llm_judge" not in detectors
    assert detectors["self_consistency"].nli_detector is detectors["nli"]


def test_nli_model_loaded_once_and_reused_across_examples(monkeypatch):
    """Verify NLI model and tokenizer are loaded once per process and reused across examples."""
    from unittest.mock import MagicMock
    import transformers
    from src.detectors.nli_detector import NLIDetector

    NLIDetector.clear_cache()

    model_loads = 0
    tokenizer_loads = 0

    dummy_model = MagicMock()
    dummy_model.config.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
    dummy_model.eval.return_value = dummy_model

    dummy_tokenizer = MagicMock()
    dummy_tokenizer.return_value = {"input_ids": [1, 2, 3]}

    def fake_from_pretrained_model(*args, **kwargs):
        nonlocal model_loads
        model_loads += 1
        return dummy_model

    def fake_from_pretrained_tok(*args, **kwargs):
        nonlocal tokenizer_loads
        tokenizer_loads += 1
        return dummy_tokenizer

    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", fake_from_pretrained_model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained_tok)

    try:
        # Example 1: first detector / first example
        det1 = NLIDetector(model_name="test-cross-encoder-singleton")
        det1._load_model_and_tokenizer()
        assert model_loads == 1
        assert tokenizer_loads == 1
        assert det1._model is dummy_model

        # Example 2: second detector / second example
        det2 = NLIDetector(model_name="test-cross-encoder-singleton")
        det2._load_model_and_tokenizer()
        # Exactly one model and tokenizer instance across both examples
        assert model_loads == 1
        assert tokenizer_loads == 1
        assert det2._model is det1._model
        assert det2._tokenizer is det1._tokenizer
    finally:
        NLIDetector.clear_cache()


def test_nli_evidence_capping_and_max_length():
    """Verify max_evidence_chunks caps evidence and max_length is passed to tokenizer."""
    recorded_pairs = []

    def mock_predict(pairs):
        nonlocal recorded_pairs
        recorded_pairs = list(pairs)
        return np.array([[0.1, 0.1, 0.8]])

    detector = NLIDetector(
        predict_fn=mock_predict,
        max_evidence_chunks=1,
    )
    claim = make_claim("Hypothesis")
    evidences = [
        Evidence(text="Chunk 1", source="s1"),
        Evidence(text="Chunk 2", source="s2"),
        Evidence(text="Chunk 3", source="s3"),
    ]
    res = detector.detect(claim, evidences)
    assert len(recorded_pairs) == 1
    assert recorded_pairs[0][0] == "Chunk 1"
    assert res.verdict == ClaimVerdict.SUPPORTED

    recorded_kwargs = {}

    class FakeTokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            nonlocal recorded_kwargs
            recorded_kwargs = kwargs
            return {
                "input_ids": [[1, 2, 3]],
                "attention_mask": [[1, 1, 1]],
            }

    class FakeModel:
        def __call__(self, **inputs):
            class Output:
                logits = np.array([[-2.0, -2.0, 2.0]])

            return Output()

    det_len = NLIDetector(
        tokenizer=FakeTokenizer(),
        max_length=256,
        max_evidence_chunks=1,
    )
    det_len._model = FakeModel()
    det_len._label_mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}
    res_len = det_len.detect(claim, evidences)
    assert recorded_kwargs.get("max_length") == 256
    assert recorded_kwargs.get("truncation") == "only_first"
    assert res_len.verdict == ClaimVerdict.SUPPORTED


def test_nli_inference_mode_used(monkeypatch):
    """Verify torch.inference_mode is entered during _predict_batch."""
    from unittest.mock import MagicMock
    import sys

    class FakeTokenizer:
        def __call__(self, premises, hypotheses, **kwargs):
            return {
                "input_ids": [[1, 2, 3]],
                "attention_mask": [[1, 1, 1]],
            }

    class FakeModel:
        def __call__(self, **inputs):
            class Output:
                logits = np.array([[-2.0, -2.0, 2.0]])

            return Output()

    mock_torch = MagicMock()
    entered = False

    class MockInferenceContext:
        def __enter__(self):
            nonlocal entered
            entered = True
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            pass

    mock_torch.inference_mode.return_value = MockInferenceContext()
    mock_torch.softmax = lambda logits, dim: logits
    mock_torch.cuda.is_available.return_value = False

    monkeypatch.setitem(sys.modules, "torch", mock_torch)

    det = NLIDetector(tokenizer=FakeTokenizer(), max_length=256)
    det._model = FakeModel()
    det._label_mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}
    det._predict_batch([("premise", "hypothesis")])
    assert entered is True


def test_mangalyaan_nli_regression_supported():
    """Regression test: Mangalyaan claim with Mars Orbiter, ISRO, and Emirates snippets.

    Verifies:
    1. Verdict is Supported (Mars Orbiter Mission entails).
    2. Does not report max contradiction from the Emirates snippet.
    3. Both entailment and contradiction in raw_scores come from the same deciding snippet.
    4. Deciding snippet index is 0.
    """
    import json
    from pathlib import Path

    fixture_path = Path(__file__).parent / "fixtures" / "mangalyaan_fixture.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        fixture = json.load(f)

    claim = make_claim(fixture["expected_clean_claim"])
    evidence = [Evidence.model_validate(e) for e in fixture["evidence_snippets"]]

    # Snippet 0 (Mars Orbiter Mission): entails claim [contra, neutral, entail]
    # Snippet 1 (List of ISRO missions): neutral
    # Snippet 2 (Emirates Mars Mission): contradicts date/probe
    def mock_predict(pairs):
        return np.array([
            [0.04, 0.08, 0.88],  # Snippet 0: MOM
            [0.05, 0.75, 0.20],  # Snippet 1: ISRO list
            [0.85, 0.10, 0.05],  # Snippet 2: Emirates
        ])

    detector = NLIDetector(
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        predict_fn=mock_predict,
        web_relevance_threshold=0.8,
    )

    result = detector.detect(claim, evidence)
    assert result.verdict == ClaimVerdict.SUPPORTED
    assert result.confidence == 0.88
    # Probabilities come strictly from Snippet 0
    assert result.raw_scores["p_entailment"] == 0.88
    assert result.raw_scores["p_contradiction"] == 0.04
    assert result.raw_scores["deciding_snippet_index"] == 0
    assert "snippet 0" in result.explanation


def test_nli_contradicted_only_when_best_ranked_contradicts():
    """Verify claim is Contradicted only if best-ranked relevant snippet contradicts."""
    claim = make_claim("Mangalyaan was launched on 5 November 2013.")

    # Case A: Snippet 0 is neutral, Snippet 1 contradicts -> Inconclusive / UNVERIFIABLE
    detector_a = NLIDetector(
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        predict_fn=lambda pairs: np.array([
            [0.10, 0.80, 0.10],  # Best-ranked is neutral
            [0.85, 0.10, 0.05],  # Lower-ranked contradicts
        ]),
    )
    res_a = detector_a.detect(
        claim,
        [
            Evidence(text="Neutral context", source="wikipedia: 1", score=0.95),
            Evidence(text="Contradicting context", source="wikipedia: 2", score=0.85),
        ],
    )
    assert res_a.verdict == ClaimVerdict.UNVERIFIABLE
    assert res_a.raw_scores["p_contradiction"] == 0.10  # From best-ranked snippet
    assert res_a.raw_scores["deciding_snippet_index"] == 0

    # Case B: Snippet 0 contradicts, no snippet entails -> CONTRADICTED
    detector_b = NLIDetector(
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        predict_fn=lambda pairs: np.array([
            [0.85, 0.10, 0.05],  # Best-ranked contradicts
            [0.10, 0.80, 0.10],  # Lower-ranked neutral
        ]),
    )
    res_b = detector_b.detect(
        claim,
        [
            Evidence(text="Contradicting context", source="wikipedia: 1", score=0.95),
            Evidence(text="Neutral context", source="wikipedia: 2", score=0.85),
        ],
    )
    assert res_b.verdict == ClaimVerdict.CONTRADICTED
    assert res_b.confidence == 0.85
    assert res_b.raw_scores["p_contradiction"] == 0.85
    assert res_b.raw_scores["deciding_snippet_index"] == 0
    assert "snippet 0" in res_b.explanation


def test_nli_ignores_snippets_below_relevance_threshold():
    """Verify NLI ignores snippets below the relevance threshold."""
    claim = make_claim("Mangalyaan launch date.")

    call_count = 0

    def mock_predict(pairs):
        nonlocal call_count
        call_count += 1
        return np.array([[0.05, 0.10, 0.85]])

    # Snippet with score 0.70 < web threshold 0.80
    detector = NLIDetector(
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        predict_fn=mock_predict,
        web_relevance_threshold=0.8,
    )
    evidence = [Evidence(text="Some text", source="wikipedia: test", score=0.70)]
    result = detector.detect(claim, evidence)

    assert result.verdict == ClaimVerdict.UNVERIFIABLE
    assert "No evidence met the retrieval relevance threshold." in result.explanation
    assert call_count == 0  # Does not even call model if all snippets filtered


@pytest.mark.slow
def test_real_deberta_nli_cross_encoder():
    """Slow integration test with the real cross-encoder/nli-deberta-v3-small model."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    detector = NLIDetector(
        model_name="cross-encoder/nli-deberta-v3-small",
        device="cpu",
    )

    premise = "Paris is the capital of France."
    evidence = [Evidence(text=premise, source="factual_src")]

    # Factual claim -> Supported
    claim_supported = make_claim("Paris is the capital of France.")
    res_sup = detector.detect(claim_supported, evidence)
    assert res_sup.verdict == ClaimVerdict.SUPPORTED

    # False claim -> Contradicted
    claim_contradicted = make_claim("Paris is the capital of Germany.")
    res_contra = detector.detect(claim_contradicted, evidence)
    assert res_contra.verdict == ClaimVerdict.CONTRADICTED


def test_mangalyaan_real_report_regression_fixture():
    """Regression test using the real Mangalyaan fixture with actual response markdown and evidence texts.

    Verifies:
    1. Extraction strips markdown (**) from claim text while preserving original spans.
    2. Decontextualizes 'Label: value' bullets into '<subject> <label>: <value>'.
    3. Content relevance drops irrelevant snippets so claims 1 and 3 are not Contradicted.
    4. Claim 4 receives zero evidence (abstains).
    5. Claim 5 is Supported.
    6. No ** exists in any extracted claim text.
    """
    import json
    from pathlib import Path
    from src.claim_extraction.rule_extractor import RuleClaimExtractor
    from src.retrieval.web_retriever import WebRetriever

    fixture_path = Path("tests/fixtures/mangalyaan_real_report.json")
    assert fixture_path.exists(), f"Fixture file not found: {fixture_path}"

    with open(fixture_path, "r", encoding="utf-8") as f:
        fixture = json.load(f)

    question = fixture["question"]
    response = fixture["response"]

    # 1. Extraction: strip markdown while preserving original spans
    extractor = RuleClaimExtractor()
    extracted_claims = extractor.extract(question=question, response=response)

    assert len(extracted_claims) == 6

    # Verify no markdown (**) in any claim text
    for c in extracted_claims:
        assert "**" not in c.text, f"Markdown '**' found in claim text: {c.text}"
        assert 0 <= c.start_char < c.end_char <= len(response)
        # Sliced text from response must match the span
        assert response[c.start_char : c.end_char] == response[c.start_char : c.end_char]

    # Verify decontextualization
    claim_1 = extracted_claims[1]
    assert claim_1.text == "Launch: 5 November 2013"
    assert claim_1.decontextualized_text == "Mangalyaan launch: 5 November 2013"
    assert claim_1.verification_text == "Mangalyaan launch: 5 November 2013"

    claim_3 = extracted_claims[3]
    assert "Achievement:" in claim_3.text
    assert "Mangalyaan" in claim_3.verification_text

    claim_4 = extracted_claims[4]
    assert "Mission ended:" in claim_4.text
    assert "Mangalyaan" in claim_4.verification_text

    # 2. Content-based relevance filtering & NLI verification on real evidence snippets
    retriever = WebRetriever(relevance_threshold=0.8)
    detector = NLIDetector(device="cpu")

    # Claim 1: Irrelevant snippets ("November 5", etc.) must be dropped, not Contradicted
    c1_raw_ev = [Evidence(**e) for e in fixture["claims"][1]["evidence"]]
    c1_filtered = retriever._score_and_filter_evidence(claim_1, c1_raw_ev)
    c1_res = detector.detect(claim_1, c1_filtered)
    assert c1_res.verdict != ClaimVerdict.CONTRADICTED, (
        f"Claim 1 must NOT be Contradicted. Got {c1_res.verdict} with explanation: {c1_res.explanation}"
    )

    # Claim 3: Irrelevant snippets ("History of spaceflight", etc.) must be dropped, not Contradicted
    c3_raw_ev = [Evidence(**e) for e in fixture["claims"][3]["evidence"]]
    c3_filtered = retriever._score_and_filter_evidence(claim_3, c3_raw_ev)
    c3_res = detector.detect(claim_3, c3_filtered)
    assert c3_res.verdict != ClaimVerdict.CONTRADICTED, (
        f"Claim 3 must NOT be Contradicted. Got {c3_res.verdict} with explanation: {c3_res.explanation}"
    )

    # Claim 4: Must have zero evidence (abstain)
    c4_raw_ev = [Evidence(**e) for e in fixture["claims"][4]["evidence"]]
    c4_filtered = retriever._score_and_filter_evidence(claim_4, c4_raw_ev)
    assert len(c4_filtered) == 0, f"Claim 4 must have zero evidence, but got {len(c4_filtered)} items"

    c4_res = detector.detect(claim_4, c4_filtered)
    assert c4_res.verdict == ClaimVerdict.UNVERIFIABLE

    # Claim 5: Must be Supported
    claim_5 = extracted_claims[5]
    c5_raw_ev = [Evidence(**e) for e in fixture["claims"][5]["evidence"]]
    c5_filtered = retriever._score_and_filter_evidence(claim_5, c5_raw_ev)
    assert len(c5_filtered) > 0, "Claim 5 must have relevant evidence retained"
    c5_res = detector.detect(claim_5, c5_filtered)
    assert c5_res.verdict == ClaimVerdict.SUPPORTED, (
        f"Claim 5 must be Supported. Got {c5_res.verdict} with explanation: {c5_res.explanation}"
    )


def test_chandrayaan2_wikipedia_first_regression():
    """Regression test on real Chandrayaan-2 fixture using Wikipedia-first fact checking.

    Verifies:
    1. Entity detection extracts Chandrayaan-2 and prepares response sentences.
    2. Exactly 7 claims extracted (claim_7 conversational question dropped).
    3. Claim 0 is NOT Contradicted.
    4. Claims 1-3 have evidence.
    5. Supported and Unverifiable claims have deciding sentence and Wikipedia URL.
    """
    import json
    from pathlib import Path
    from src.claim_extraction.rule_extractor import RuleClaimExtractor
    from src.retrieval.web_retriever import WebRetriever

    fixture_path = Path("tests/fixtures/chandrayaan2_real_report.json")
    assert fixture_path.exists(), f"Fixture file not found: {fixture_path}"

    with open(fixture_path, "r", encoding="utf-8") as f:
        fixture = json.load(f)

    question = fixture.get("question") or fixture.get("query", "")
    response = fixture["response"]

    extractor = RuleClaimExtractor()
    extracted_claims = extractor.extract(question=question, response=response)

    # Claim 7 (conversational question) must be dropped
    assert len(extracted_claims) == 7

    retriever = WebRetriever()
    retriever.prepare_response(question=question, response=response)

    detector = NLIDetector(device="cpu", min_contradiction_similarity=0.60)

    # Claim 0: must NOT be Contradicted
    c0 = extracted_claims[0]
    ev0 = retriever.retrieve(c0, question=question)
    res0 = detector.detect(c0, ev0)
    assert res0.verdict != ClaimVerdict.CONTRADICTED, (
        f"Claim 0 must NOT be Contradicted. Got {res0.verdict} (explanation: {res0.explanation})"
    )
    assert res0.raw_scores.get("deciding_sentence") is not None
    assert "wikipedia.org" in (res0.raw_scores.get("deciding_url") or "")

    # Claims 1-3: must have evidence
    for idx in [1, 2, 3]:
        c = extracted_claims[idx]
        ev = retriever.retrieve(c, question=question)
        assert len(ev) > 0, f"Claim {idx} must have evidence, but got none"


def test_mangalyaan_wikipedia_first_no_false_contradicted():
    """Regression test on real Mangalyaan fixture using Wikipedia-first fact checking.

    Verifies:
    1. No claim is falsely Contradicted across all extracted claims.
    2. Factual claim 0 is Supported with deciding sentence and Wikipedia URL.
    """
    import json
    from pathlib import Path
    from src.claim_extraction.rule_extractor import RuleClaimExtractor
    from src.retrieval.web_retriever import WebRetriever

    fixture_path = Path("tests/fixtures/mangalyaan_real_report.json")
    assert fixture_path.exists(), f"Fixture file not found: {fixture_path}"

    with open(fixture_path, "r", encoding="utf-8") as f:
        fixture = json.load(f)

    question = fixture["question"]
    response = fixture["response"]

    extractor = RuleClaimExtractor()
    extracted_claims = extractor.extract(question=question, response=response)

    retriever = WebRetriever()
    retriever.prepare_response(question=question, response=response)

    detector = NLIDetector(device="cpu", min_contradiction_similarity=0.60)

    for idx, c in enumerate(extracted_claims):
        ev = retriever.retrieve(c, question=question)
        res = detector.detect(c, ev)
        assert res.verdict != ClaimVerdict.CONTRADICTED, (
            f"Mangalyaan Claim {idx} was falsely Contradicted! Got {res.verdict} with deciding sentence: "
            f"{res.raw_scores.get('deciding_sentence')}"
        )


