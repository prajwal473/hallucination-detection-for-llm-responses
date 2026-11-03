"""Weighted ensemble score aggregator with dynamic weight renormalization."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
from src.aggregation.base import BaseAggregator
from src.config import AggregationDecisionThresholds
from src.models import ClaimVerdict, DetectorResult


class WeightedEnsembleAggregator(BaseAggregator):
    """Combines detector outputs via weighted voting, dynamically renormalizing over voting detectors."""

    def __init__(
        self,
        default_weights: Optional[Dict[str, float]] = None,
        decision_thresholds: Optional[AggregationDecisionThresholds] = None,
    ) -> None:
        self.default_weights = default_weights or {
            "nli": 0.40,
            "llm_judge": 0.45,
            "self_consistency": 0.15,
        }
        self.decision_thresholds = decision_thresholds or AggregationDecisionThresholds()

    def aggregate(
        self,
        claim_results: Dict[str, DetectorResult],
    ) -> Tuple[ClaimVerdict, float, str]:
        """Aggregate detector outputs using normalized weighted voting."""
        voting_risks: Dict[str, float] = {}
        for name, res in claim_results.items():
            risk, has_voted = self.convert_to_risk(res)
            if has_voted and risk is not None:
                voting_risks[name] = risk

        # If nobody voted (all abstained or error)
        if not voting_risks:
            return (
                ClaimVerdict.UNVERIFIABLE,
                0.50,
                "No detector could judge this claim (all abstained or encountered errors).",
            )

        # Renormalize weights among detectors that voted
        total_raw_weight = sum(self.default_weights.get(name, 1.0) for name in voting_risks)
        if total_raw_weight <= 0:
            total_raw_weight = len(voting_risks)

        weighted_score = 0.0
        for name, risk in voting_risks.items():
            norm_weight = self.default_weights.get(name, 1.0) / total_raw_weight
            weighted_score += risk * norm_weight

        # Decision rule from configured cutoffs
        if weighted_score <= self.decision_thresholds.supported_cutoff:
            verdict = ClaimVerdict.SUPPORTED
        elif weighted_score >= self.decision_thresholds.contradicted_cutoff:
            verdict = ClaimVerdict.CONTRADICTED
        else:
            verdict = ClaimVerdict.UNVERIFIABLE

        # Compile detailed explanation
        vote_summaries = []
        for name, res in claim_results.items():
            exp = res.explanation or "no explanation"
            if res.error:
                status = "ERROR"
            elif res.verdict == ClaimVerdict.UNVERIFIABLE and res.confidence == 0.0:
                status = "ABSTAINED"
            else:
                status = f"{res.verdict.value} (conf={res.confidence:.2f})"
            vote_summaries.append(f"{name}: {status} - {exp}")

        explanation = (
            f"Consensus hallucination score: {weighted_score:.2f} ({verdict.value}). "
            f"Detector breakdown: [{'; '.join(vote_summaries)}]"
        )

        return (verdict, float(weighted_score), explanation)
