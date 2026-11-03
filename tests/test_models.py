"""Unit tests for core domain models."""

import pytest
from pydantic import ValidationError

from src.models import (
    Claim,
    ClaimVerdict,
    ClaimVerification,
    DetectorResult,
    Evidence,
    HallucinationReport,
    JudgeVerdictPayload,
)


def test_claim_valid_offsets():
    claim = Claim(
        claim_id="claim_0",
        text="Paris is the capital of France.",
        start_char=0,
        end_char=31,
    )
    assert claim.claim_id == "claim_0"
    assert claim.text == "Paris is the capital of France."
    assert claim.start_char == 0
    assert claim.end_char == 31


def test_claim_invalid_offsets():
    with pytest.raises(ValidationError):
        Claim(
            claim_id="claim_bad",
            text="Invalid",
            start_char=20,
            end_char=10,  # Invalid: end < start
        )


def test_evidence_model():
    evidence = Evidence(
        text="Paris is the capital and most populous city of France.",
        source="wikipedia: Paris",
        score=0.92,
    )
    assert evidence.score == 0.92
    assert "Paris" in evidence.source


def test_detector_result():
    res = DetectorResult(
        detector_name="nli",
        verdict=ClaimVerdict.SUPPORTED,
        confidence=0.88,
        raw_scores={"entailment": 0.88, "contradiction": 0.02, "neutral": 0.10},
        explanation="Premise entails hypothesis.",
    )
    assert res.verdict == ClaimVerdict.SUPPORTED
    assert res.confidence == 0.88


def test_hallucination_report_aggregation_properties():
    c1 = Claim(claim_id="c1", text="Supported fact", start_char=0, end_char=14)
    c2 = Claim(claim_id="c2", text="Hallucinated fact", start_char=15, end_char=32)
    c3 = Claim(claim_id="c3", text="Unknown fact", start_char=33, end_char=45)

    cv1 = ClaimVerification(
        claim=c1,
        final_verdict=ClaimVerdict.SUPPORTED,
        hallucination_score=0.05,
        explanation="Supported by context.",
    )
    cv2 = ClaimVerification(
        claim=c2,
        final_verdict=ClaimVerdict.CONTRADICTED,
        hallucination_score=0.95,
        explanation="Direct contradiction.",
    )
    cv3 = ClaimVerification(
        claim=c3,
        final_verdict=ClaimVerdict.UNVERIFIABLE,
        hallucination_score=0.50,
        explanation="No evidence.",
    )

    report = HallucinationReport(
        question="What are these facts?",
        response="Supported fact Hallucinated fact Unknown fact",
        claims=[cv1, cv2, cv3],
        overall_score=0.50,
        hallucinated_spans=[(15, 32)],
        supported_spans=[(0, 14)],
    )

    assert report.total_claims == 3
    assert report.supported_count == 1
    assert report.contradicted_count == 1
    assert report.unverifiable_count == 1
    assert report.hallucinated_spans == [(15, 32)]


def test_judge_verdict_payload_parsing():
    payload = JudgeVerdictPayload(
        verdict=ClaimVerdict.SUPPORTED,
        confidence=0.95,
        explanation="Clear logical alignment.",
    )
    json_str = payload.model_dump_json()
    reconstructed = JudgeVerdictPayload.model_validate_json(json_str)
    assert reconstructed.verdict == ClaimVerdict.SUPPORTED
