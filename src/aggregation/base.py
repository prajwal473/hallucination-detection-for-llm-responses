"""Abstract base aggregator and detector risk conversion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple
from src.models import ClaimVerdict, DetectorResult


class BaseAggregator(ABC):
    """Abstract interface for aggregating multi-detector outputs into a unified verdict and score."""

    @staticmethod
    def convert_to_risk(result: DetectorResult) -> Tuple[Optional[float], bool]:
        """Convert a DetectorResult into a continuous hallucination risk score in [0.0, 1.0].

        Risk Mapping:
        - Supported -> 0.5 - 0.5 * confidence  (maps to [0.0, 0.5], lower risk)
        - Contradicted -> 0.5 + 0.5 * confidence  (maps to [0.5, 1.0], higher risk)
        - Unverifiable with confidence > 0 -> 0.5 (neutral)
        - Error or Abstention (Unverifiable with confidence == 0 or error=True) -> (None, False) (no vote)

        Returns:
            Tuple of (risk_score_or_none, has_voted_bool).
        """
        if result.error:
            return (None, False)

        # Abstention: Unverifiable with 0 confidence
        if result.verdict == ClaimVerdict.UNVERIFIABLE and result.confidence == 0.0:
            return (None, False)

        conf = max(0.0, min(1.0, result.confidence))

        if result.verdict == ClaimVerdict.SUPPORTED:
            risk = 0.5 - (0.5 * conf)
            return (float(risk), True)

        if result.verdict == ClaimVerdict.CONTRADICTED:
            risk = 0.5 + (0.5 * conf)
            return (float(risk), True)

        # Unverifiable with confidence > 0
        return (0.5, True)

    @abstractmethod
    def aggregate(
        self,
        claim_results: Dict[str, DetectorResult],
    ) -> Tuple[ClaimVerdict, float, str]:
        """Aggregate detector outputs for a claim.

        Args:
            claim_results: Mapping of detector name to DetectorResult.

        Returns:
            Tuple of (final_verdict, hallucination_score [0..1], explanation).
        """
        pass
