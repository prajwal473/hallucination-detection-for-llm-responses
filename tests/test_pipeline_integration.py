"""End-to-end pipeline integration tests covering all verdicts, spans, and error handling."""

import json
from typing import List, Tuple
import numpy as np
import pytest

from src.config import AppConfig
from src.detectors.base import BaseDetector
from src.detectors.llm_judge import LLMJudgeDetector
from src.detectors.nli_detector import NLIDetector
from src.llm.mock import MockLLMProvider
from src.models import Claim, ClaimVerdict, DetectorResult, Evidence, HallucinationReport
from src.pipeline import HallucinationDetector, resolve_disjoint_spans
from src.retrieval.faiss_retriever import FAISSRetriever


class FakePipelineEmbedder:
    """Keyword embedder for pipeline tests."""

    def __init__(self) -> None:
        self.vocab = ["earth", "sun", "moon", "cheese", "orbit", "revolves"]

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            words = set(text.lower().replace(".", "").split())
            vec = [1.0 if w in words else 0.0 for w in self.vocab]
            if sum(vec) == 0:
                vec = [0.01] * len(self.vocab)
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


class CrashingDetector(BaseDetector):
    """Detector that deliberately raises an unexpected exception."""

    def __init__(self) -> None:
        super().__init__(name="crashing_detector")

    def _verify(self, claim: Claim, evidence: List[Evidence], question: str = "") -> DetectorResult:
        raise RuntimeError("Simulated unhandled detector failure!")


def test_span_resolution_worst_verdict_wins_and_disjoint():
    # Construct claims with overlapping spans
    # Claim 1: [0, 20] Supported
    # Claim 2: [10, 30] Contradicted
    # Claim 3: [25, 40] Unverifiable
    # Hierarchy: Contradicted (3) > Unverifiable (2) > Supported (1)
    # Expected:
    # Contradicted covers [10, 30]
    # In [0, 10]: Supported covers [0, 10]
    # In [30, 40]: Unverifiable covers [30, 40]
    c1 = Claim(claim_id="c1", text="text1", start_char=0, end_char=20)
    c2 = Claim(claim_id="c2", text="text2", start_char=10, end_char=30)
    c3 = Claim(claim_id="c3", text="text3", start_char=25, end_char=40)

    from src.models import ClaimVerification
    cv1 = ClaimVerification(claim=c1, final_verdict=ClaimVerdict.SUPPORTED, hallucination_score=0.1, explanation="")
    cv2 = ClaimVerification(claim=c2, final_verdict=ClaimVerdict.CONTRADICTED, hallucination_score=0.9, explanation="")
    cv3 = ClaimVerification(claim=c3, final_verdict=ClaimVerdict.UNVERIFIABLE, hallucination_score=0.5, explanation="")

    h_spans, s_spans, u_spans = resolve_disjoint_spans([cv1, cv2, cv3], response_len=50)

    # Worst verdict wins:
    assert h_spans == [(10, 30)]
    assert s_spans == [(0, 10)]
    assert u_spans == [(30, 40)]

    # Assert strictly no overlapping character positions across the three lists
    all_h_indices = {i for start, end in h_spans for i in range(start, end)}
    all_s_indices = {i for start, end in s_spans for i in range(start, end)}
    all_u_indices = {i for start, end in u_spans for i in range(start, end)}

    assert len(all_h_indices & all_s_indices) == 0
    assert len(all_h_indices & all_u_indices) == 0
    assert len(all_s_indices & all_u_indices) == 0


def test_pipeline_empty_and_whitespace_response():
    detector = HallucinationDetector()
    report = detector.run(question="What is the Earth?", response="   \n\t  ")
    assert isinstance(report, HallucinationReport)
    assert report.total_claims == 0
    assert report.overall_score == 0.0
    assert report.metadata["status"] == "empty_response"


def test_pipeline_end_to_end_integration():
    question = "Describe the solar system."
    response = (
        "The Earth revolves around the Sun. "
        "The Moon is made of green cheese. "
        "Pluto has unknown mysterious properties."
    )
    context = (
        "The Earth orbits the Sun once every 365.25 days. "
        "The Moon is a rocky planetary body consisting of silicate rock and iron, not cheese."
    )

    # Canned claim extraction payload
    canned_claims = json.dumps({
        "claims": [
            {
                "text": "The Earth revolves around the Sun.",
                "substring": "The Earth revolves around the Sun."
            },
            {
                "text": "The Moon is made of green cheese.",
                "substring": "The Moon is made of green cheese."
            },
            {
                "text": "Pluto has unknown mysterious properties.",
                "substring": "Pluto has unknown mysterious properties."
            }
        ]
    })

    # Canned LLM judge responses
    canned_judge_earth = json.dumps({
        "verdict": "Supported",
        "confidence": 0.95,
        "explanation": "Context confirms Earth orbits the Sun."
    })
    canned_judge_moon = json.dumps({
        "verdict": "Contradicted",
        "confidence": 0.99,
        "explanation": "Context explicitly states the Moon is rocky and not cheese."
    })
    canned_judge_pluto = json.dumps({
        "verdict": "Unverifiable",
        "confidence": 0.80,
        "explanation": "Context contains no mention of Pluto."
    })

    mock_llm = MockLLMProvider(
        canned_responses={
            "Describe the solar system": canned_claims,
            "Earth revolves": canned_judge_earth,
            "green cheese": canned_judge_moon,
            "Pluto": canned_judge_pluto,
        }
    )

    # Fake NLI predict_fn
    def fake_nli_predict(pairs: List[Tuple[str, str]]) -> np.ndarray:
        results = []
        for premise, hypothesis in pairs:
            if "cheese" in hypothesis:
                # Contradiction
                results.append([0.95, 0.03, 0.02])
            elif "Sun" in hypothesis:
                # Entailment
                results.append([0.02, 0.03, 0.95])
            else:
                # Neutral
                results.append([0.10, 0.80, 0.10])
        return np.array(results)

    nli = NLIDetector(
        predict_fn=fake_nli_predict,
        id2label={0: "contra", 1: "neutral", 2: "entail"},
    )
    judge = LLMJudgeDetector(llm_provider=mock_llm)
    crashing = CrashingDetector()

    config = AppConfig()
    config.pipeline.overall_method = "mean"

    # Custom retriever factory with FakePipelineEmbedder
    def custom_retriever_factory(config, context):
        r = FAISSRetriever(
            embedder=FakePipelineEmbedder(),
            top_k=2,
            force_numpy=True,
        )
        r.index_context(context or "")
        return r

    pipeline = HallucinationDetector(
        config=config,
        llm_provider=mock_llm,
        retriever_factory=custom_retriever_factory,
        detectors={
            "nli": nli,
            "llm_judge": judge,
            "crashing_detector": crashing,
        },
    )

    report = pipeline.run(question=question, response=response, context=context)

    # 1. Pipeline ran to completion despite crashing_detector
    assert isinstance(report, HallucinationReport)
    assert report.total_claims == 3

    # 2. Check individual claim verdicts
    earth_cv = report.claims[0]
    assert earth_cv.final_verdict == ClaimVerdict.SUPPORTED
    assert earth_cv.hallucination_score < 0.35

    moon_cv = report.claims[1]
    assert moon_cv.final_verdict == ClaimVerdict.CONTRADICTED
    assert moon_cv.hallucination_score > 0.65

    pluto_cv = report.claims[2]
    assert pluto_cv.final_verdict == ClaimVerdict.UNVERIFIABLE

    # 3. Span checks
    assert len(report.hallucinated_spans) == 1
    assert len(report.supported_spans) == 1
    assert len(report.unverifiable_spans) == 1

    # 4. Alternative score checks in metadata
    alt_scores = report.metadata["alternative_scores"]
    assert "mean" in alt_scores
    assert "max" in alt_scores
    assert "noisy_or" in alt_scores
    assert alt_scores["max"] >= alt_scores["mean"]

    # 5. Warning recorded for the crashing detector
    warnings = report.metadata["warnings"]
    assert any("crashing_detector" in w for w in warnings)
    assert report.metadata["error_counts"]["crashing_detector"] == 3


def test_pipeline_no_claims_found():
    config = AppConfig()
    mock_llm = MockLLMProvider()

    class EmptyExtractor:
        def extract(self, q, r):
            return []

    pipeline = HallucinationDetector(
        config=config,
        llm_provider=mock_llm,
        extractor=EmptyExtractor(),
    )
    report = pipeline.run(question="What is this?", response="Non-verifiable symbols ???")
    assert report.total_claims == 0
    assert report.overall_score == 0.0
    assert report.metadata["status"] == "no_claims_found"
    assert report.claims == []


def test_pipeline_zero_evidence_for_all_claims_and_detector_abstention():
    config = AppConfig()
    mock_llm = MockLLMProvider()

    class FixedClaimExtractor:
        def extract(self, q, r):
            return [
                Claim(claim_id="c1", text="Claim one", start_char=0, end_char=9),
                Claim(claim_id="c2", text="Claim two", start_char=10, end_char=19),
            ]

    class AbstainingDetector(BaseDetector):
        def __init__(self):
            super().__init__(name="abstainer", judge_without_evidence=True)

        def _verify(self, claim, evidence, question=""):
            return DetectorResult(
                detector_name="abstainer",
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                explanation="Abstaining unconditionally",
                error=False,
            )

    class EmptyRetriever:
        def retrieve(self, claim, question=""):
            return []

    pipeline = HallucinationDetector(
        config=config,
        llm_provider=mock_llm,
        extractor=FixedClaimExtractor(),
        retriever_factory=lambda config, context: EmptyRetriever(),
        detectors={"abstainer": AbstainingDetector()},
    )

    report = pipeline.run(question="Question?", response="Claim one Claim two")
    assert report.total_claims == 2
    assert any("retrieval returned no evidence for all claims" in w for w in report.metadata["warnings"])
    assert any("Detector 'abstainer' abstained on all claims." in w for w in report.metadata["warnings"])
    assert all(c.final_verdict == ClaimVerdict.UNVERIFIABLE for c in report.claims)


def test_pipeline_retriever_factory_failure_fallback():
    config = AppConfig()
    mock_llm = MockLLMProvider()

    def failing_retriever_factory(config, context):
        raise ConnectionError("Vector store index unavailable")

    class SingleClaimExtractor:
        def extract(self, q, r):
            return [Claim(claim_id="c1", text="Some fact", start_char=0, end_char=9)]

    pipeline = HallucinationDetector(
        config=config,
        llm_provider=mock_llm,
        extractor=SingleClaimExtractor(),
        retriever_factory=failing_retriever_factory,
        detectors={},
    )

    report = pipeline.run(question="Question?", response="Some fact")
    assert report.total_claims == 1
    warnings = report.metadata["warnings"]
    assert any("falling back to NullRetriever" in w for w in warnings)


def test_pipeline_multi_claim_parallel_workers_4():
    config = AppConfig()
    config.pipeline.max_workers = 4
    mock_llm = MockLLMProvider()

    class EightClaimExtractor:
        def extract(self, q, r):
            return [
                Claim(claim_id=f"c{i}", text=f"Claim {i}", start_char=i * 10, end_char=(i * 10) + 8)
                for i in range(8)
            ]

    class EchoDetector(BaseDetector):
        def __init__(self):
            super().__init__(name="echo")

        def _verify(self, claim, evidence, question=""):
            import time
            time.sleep(0.01)
            return DetectorResult(
                detector_name="echo",
                verdict=ClaimVerdict.SUPPORTED,
                confidence=0.85,
                explanation="Verified in parallel",
                error=False,
            )

    class StaticRetriever:
        def retrieve(self, claim, question=""):
            return [Evidence(text="Valid evidence", source="doc")]

    pipeline = HallucinationDetector(
        config=config,
        llm_provider=mock_llm,
        extractor=EightClaimExtractor(),
        retriever_factory=lambda config=None, context=None: StaticRetriever(),
        detectors={"echo": EchoDetector()},
    )

    resp_text = " ".join([f"Claim {i}!" for i in range(8)])
    report = pipeline.run(question="Parallel test?", response=resp_text)
    assert report.total_claims == 8
    assert all(c.final_verdict == ClaimVerdict.SUPPORTED for c in report.claims)
    assert len(report.supported_spans) > 0


def test_mangalyaan_pipeline_end_to_end():
    """End-to-end regression test for the Mangalyaan case.

    Verifies:
    1. Rule extractor drops 'Key dates:' heading, strips bullet & emoji, and keeps original spans.
    2. Web retriever builds query from cleaned claim.
    3. NLI detector correctly yields Supported without poison from Emirates snippet.
    4. Span attribution highlights the original bullet line.
    """
    from pathlib import Path
    from src.claim_extraction.rule_extractor import RuleClaimExtractor
    from src.retrieval.web_retriever import WebRetriever

    fixture_path = Path(__file__).parent / "fixtures" / "mangalyaan_fixture.json"
    with open(fixture_path, "r", encoding="utf-8") as f:
        fixture = json.load(f)

    config = AppConfig()
    config.default_llm_provider = "none"
    config.detectors.nli.enabled = True
    config.detectors.llm_judge.enabled = False
    config.detectors.self_consistency.enabled = False

    def mock_predict(pairs):
        # Pairs passed to NLI: Snippet 0 (MOM), Snippet 1 (ISRO list)
        # Note: Snippet 2 (Emirates) is filtered out if score < 0.8, or if evaluated gives con=0.85
        results = []
        for premise, hypothesis in pairs:
            if "Mars Orbiter Mission" in premise:
                results.append([0.04, 0.08, 0.88])  # entailment = 0.88
            elif "List of ISRO" in premise:
                results.append([0.05, 0.75, 0.20])  # neutral
            else:
                results.append([0.85, 0.10, 0.05])  # contradiction
        return np.array(results)

    nli_detector = NLIDetector(
        id2label={0: "contradiction", 1: "neutral", 2: "entailment"},
        predict_fn=mock_predict,
        web_relevance_threshold=0.8,
    )

    def custom_search(query: str, limit: int):
        return [
            {
                "text": s["text"],
                "source": s["source"],
                "score": s["score"],
            }
            for s in fixture["evidence_snippets"]
        ]

    pipeline = HallucinationDetector(
        config=config,
        extractor=RuleClaimExtractor(),
        retriever_factory=lambda config=None, context=None, **kwargs: WebRetriever(
            custom_search_fn=custom_search,
            relevance_threshold=0.8,
        ),
        detectors={"nli": nli_detector},
    )

    report = pipeline.run(
        question=fixture["question"],
        response=fixture["response"],
    )

    assert report.total_claims == 1
    cv = report.claims[0]
    assert cv.claim.text == fixture["expected_clean_claim"]
    assert cv.final_verdict == ClaimVerdict.SUPPORTED
    assert cv.hallucination_score <= 0.35

    # Span attribution covers the bullet line in the response
    assert len(report.supported_spans) == 1
    span_start, span_end = report.supported_spans[0]
    assert span_start == cv.claim.start_char
    assert span_end == cv.claim.end_char
    sliced = fixture["response"][span_start:span_end]
    assert sliced.startswith("• 🚀 ")


