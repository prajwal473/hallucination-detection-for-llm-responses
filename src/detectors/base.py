"""Abstract base class for claim verification detectors."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Optional
from src.models import Claim, ClaimVerdict, DetectorResult, Evidence

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """Abstract interface for factual verification detectors."""

    def __init__(
        self,
        name: str,
        enabled: bool = True,
        judge_without_evidence: bool = False,
    ) -> None:
        self.name = name
        self.enabled = enabled
        self.judge_without_evidence = judge_without_evidence

    def detect(
        self,
        claim: Claim,
        evidence: List[Evidence],
        question: str = "",
    ) -> DetectorResult:
        """Evaluate a claim against retrieved evidence snippets with exception safety."""
        if not self.enabled:
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={},
                explanation=f"Detector '{self.name}' is disabled in configuration.",
                error=False,
            )

        # When evidence is empty, abstain: error=False, confidence=0.0
        if not evidence and not self.judge_without_evidence:
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={},
                explanation="No evidence provided to verify this claim.",
                error=False,
            )

        try:
            return self._verify(claim=claim, evidence=evidence, question=question)
        except Exception as e:
            logger.error(
                "Detector '%s' failed during evaluation of claim '%s': %s",
                self.name,
                claim.claim_id,
                e,
                exc_info=True,
            )
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={},
                explanation=f"Detector error during execution: {type(e).__name__}: {str(e)}",
                error=True,
            )

    @abstractmethod
    def _verify(
        self,
        claim: Claim,
        evidence: List[Evidence],
        question: str = "",
    ) -> DetectorResult:
        """Internal detector-specific verification logic."""
        pass
