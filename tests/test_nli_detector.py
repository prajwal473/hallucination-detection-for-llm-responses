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
    assert result.raw_scores["p_contradiction"] == 0.20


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
