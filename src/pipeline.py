"""End-to-end Hallucination Detection Pipeline orchestrator."""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from src.aggregation.base import BaseAggregator
from src.aggregation.factory import get_aggregator
from src.claim_extraction.base import BaseClaimExtractor
from src.claim_extraction.llm_extractor import LLMClaimExtractor
from src.claim_extraction.rule_extractor import RuleClaimExtractor
from src.config import AppConfig, load_config
from src.detectors.base import BaseDetector
from src.detectors.factory import build_detectors
from src.llm.base import BaseLLMProvider
from src.llm.factory import get_llm_provider
from src.models import (
    Claim,
    ClaimVerdict,
    ClaimVerification,
    DetectorResult,
    Evidence,
    HallucinationReport,
)
from src.retrieval.base import BaseRetriever, NullRetriever
from src.retrieval.factory import get_retriever

logger = logging.getLogger(__name__)


def resolve_disjoint_spans(
    claims: List[ClaimVerification],
    response_len: int,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Merge claim character spans such that the worst verdict wins on overlap.

    Hierarchy: Contradicted (3) > Unverifiable (2) > Supported (1).
    Guarantees no overlaps between the resulting three span lists.

    Returns:
        (hallucinated_spans, supported_spans, unverifiable_spans)
    """
    if response_len <= 0 or not claims:
        return ([], [], [])

    mask = np.zeros(response_len, dtype=np.int8)

    for cv in claims:
        start = max(0, min(cv.claim.start_char, response_len))
        end = max(start, min(cv.claim.end_char, response_len))
        if start >= end:
            continue

        if cv.final_verdict == ClaimVerdict.CONTRADICTED:
            p = 3
        elif cv.final_verdict == ClaimVerdict.UNVERIFIABLE:
            p = 2
        else:
            p = 1

        mask[start:end] = np.maximum(mask[start:end], p)

    def extract_intervals(target_priority: int) -> List[Tuple[int, int]]:
        intervals: List[Tuple[int, int]] = []
        in_interval = False
        start_idx = 0

        for i in range(response_len):
            if mask[i] == target_priority:
                if not in_interval:
                    in_interval = True
                    start_idx = i
            else:
                if in_interval:
                    intervals.append((start_idx, i))
                    in_interval = False

        if in_interval:
            intervals.append((start_idx, response_len))

        return intervals

    contradicted_spans = extract_intervals(3)
    unverifiable_spans = extract_intervals(2)
    supported_spans = extract_intervals(1)

    return (contradicted_spans, supported_spans, unverifiable_spans)


class HallucinationDetector:
    """Production orchestrator combining claim extraction, retrieval, multi-detector verification, and ensembling."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        retriever_factory: Optional[Callable[..., BaseRetriever]] = None,
        detectors: Optional[Dict[str, BaseDetector]] = None,
        extractor: Optional[BaseClaimExtractor] = None,
        aggregator: Optional[BaseAggregator] = None,
    ) -> None:
        self.config = config or load_config()
        self.llm_provider = llm_provider or get_llm_provider(self.config.default_llm_provider)

        # Claim Extractor setup
        if extractor is not None:
            self.extractor = extractor
        else:
            if self.config.claim_extraction.method == "llm":
                self.extractor = LLMClaimExtractor(
                    llm_provider=self.llm_provider,
                    max_claims=self.config.claim_extraction.max_claims,
                    fallback_to_rule=self.config.claim_extraction.fallback_to_rule,
                    temperature=self.config.claim_extraction.llm.temperature,
                )
            else:
                self.extractor = RuleClaimExtractor(max_claims=self.config.claim_extraction.max_claims)

        # Evidence Retriever Factory
        self.retriever_factory = retriever_factory or get_retriever

        # Verification Detectors setup
        self.detectors = (
            detectors if detectors is not None else build_detectors(self.config, self.llm_provider)
        )

        # Score Aggregator setup
        self.aggregator = aggregator or get_aggregator(self.config)

    def run(
        self,
        question: str,
        response: str,
        context: Optional[str] = None,
        precomputed_samples: Optional[List[str]] = None,
    ) -> HallucinationReport:
        """Execute full hallucination detection pipeline."""
        if "self_consistency" in self.detectors and hasattr(
            self.detectors["self_consistency"], "set_precomputed_samples"
        ):
            self.detectors["self_consistency"].set_precomputed_samples(precomputed_samples)

        start_total = time.perf_counter()
        elapsed: Dict[str, float] = {}
        warnings: List[str] = []

        # 1. Edge Case: Empty or whitespace response
        if not response or not response.strip():
            return HallucinationReport(
                question=question,
                response=response,
                claims=[],
                overall_score=0.0,
                hallucinated_spans=[],
                supported_spans=[],
                unverifiable_spans=[],
                metadata={
                    "status": "empty_response",
                    "claim_count": 0,
                    "detectors_used": list(self.detectors.keys()),
                    "retrieval_mode": "none",
                },
            )

        # 2. Stage 1: Claim Extraction
        t0 = time.perf_counter()
        try:
            claims = self.extractor.extract(question, response)
        except Exception as e:
            logger.error("Claim extraction failed unexpectedly: %s", e)
            claims = []
            warnings.append(f"Claim extraction error: {str(e)}")
        elapsed["extraction"] = time.perf_counter() - t0

        if not claims:
            return HallucinationReport(
                question=question,
                response=response,
                claims=[],
                overall_score=0.0,
                hallucinated_spans=[],
                supported_spans=[],
                unverifiable_spans=[],
                metadata={
                    "status": "no_claims_found",
                    "claim_count": 0,
                    "elapsed_times": elapsed,
                    "warnings": warnings,
                },
            )

        # 3. Stage 2: Evidence Retrieval
        t0 = time.perf_counter()
        retrieval_mode = "none"
        if context and context.strip():
            retrieval_mode = "context"
        elif self.config.retrieval.allow_web_fallback:
            retrieval_mode = "web"

        try:
            retriever = self.retriever_factory(config=self.config, context=context)
        except Exception as e:
            logger.error("Failed to build retriever: %s", e)
            warnings.append(f"Retriever initialization failed; falling back to NullRetriever ({str(e)})")
            retriever = NullRetriever()

        # Prepare response-level Wikipedia cache and embeddings if retriever supports it
        if hasattr(retriever, "prepare_response"):
            try:
                retriever.prepare_response(question=question, response=response)
            except Exception as e:
                logger.warning("Retriever prepare_response failed: %s", e)

        claim_evidence: Dict[str, List[Evidence]] = {}
        for claim in claims:
            try:
                claim_evidence[claim.claim_id] = retriever.retrieve(claim, question=question)
            except Exception as e:
                logger.warning("Retrieval failed for claim %s: %s", claim.claim_id, e)
                claim_evidence[claim.claim_id] = []
        elapsed["retrieval"] = time.perf_counter() - t0

        total_ev_count = sum(len(evs) for evs in claim_evidence.values())
        context_provided = bool(context and str(context).strip())
        context_zero_evidence = bool(context_provided and len(claims) > 0 and total_ev_count == 0)
        if len(claims) > 0 and total_ev_count == 0:
            warnings.append("retrieval returned no evidence for all claims")

        # 4. Stage 3: Verification per claim (Concurrent)
        t0 = time.perf_counter()

        def verify_single_claim(claim: Claim) -> ClaimVerification:
            evs = claim_evidence.get(claim.claim_id, [])
            results: Dict[str, DetectorResult] = {}

            for det_name, detector in self.detectors.items():
                try:
                    res = detector.detect(claim=claim, evidence=evs, question=question)
                    results[det_name] = res
                except Exception as det_err:
                    logger.error("Detector %s crashed for claim %s: %s", det_name, claim.claim_id, det_err)
                    results[det_name] = DetectorResult(
                        detector_name=det_name,
                        verdict=ClaimVerdict.UNVERIFIABLE,
                        confidence=0.0,
                        raw_scores={},
                        explanation=f"Detector error: {str(det_err)}",
                        error=True,
                    )

            # Aggregate
            final_verdict, score, exp = self.aggregator.aggregate(results)

            return ClaimVerification(
                claim=claim,
                evidence=evs,
                detector_results=results,
                final_verdict=final_verdict,
                hallucination_score=score,
                explanation=exp,
            )

        max_workers = max(1, self.config.pipeline.max_workers)
        if getattr(self.config.llm, "max_requests_per_minute", None) and self.config.llm.max_requests_per_minute > 0:
            max_workers = 1
        claim_verifications: List[ClaimVerification] = []

        if len(claims) == 1 or max_workers == 1:
            claim_verifications = [verify_single_claim(c) for c in claims]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                claim_verifications = list(executor.map(verify_single_claim, claims))

        elapsed["verification"] = time.perf_counter() - t0
        elapsed["total"] = time.perf_counter() - start_total

        # 5. Stage 4: Overall score aggregation
        claim_scores = [cv.hallucination_score for cv in claim_verifications]
        mean_score = float(np.mean(claim_scores))
        max_score = float(np.max(claim_scores))
        noisy_or = float(1.0 - np.prod([1.0 - s for s in claim_scores]))

        overall_method = self.config.pipeline.overall_method.lower().strip()
        if overall_method == "max":
            primary_score = max_score
        elif overall_method == "noisy_or":
            primary_score = noisy_or
        else:
            primary_score = mean_score

        # 6. Stage 5: Disjoint Span Resolution (Contradicted > Unverifiable > Supported)
        h_spans, s_spans, u_spans = resolve_disjoint_spans(claim_verifications, len(response))

        # 7. Check for detector systematic failures and abstentions
        error_counts: Dict[str, int] = {}
        for det_name in self.detectors:
            err_count = sum(
                1 for cv in claim_verifications
                if cv.detector_results.get(
                    det_name,
                    DetectorResult(detector_name=det_name, verdict=ClaimVerdict.UNVERIFIABLE, confidence=0, error=True)
                ).error
            )
            error_counts[det_name] = err_count
            if err_count == len(claims) and len(claims) > 0:
                warnings.append(f"Detector '{det_name}' failed with errors on all claims.")
            else:
                abstained_count = sum(
                    1 for cv in claim_verifications
                    if det_name in cv.detector_results
                    and cv.detector_results[det_name].verdict == ClaimVerdict.UNVERIFIABLE
                    and cv.detector_results[det_name].confidence == 0.0
                    and not cv.detector_results[det_name].error
                )
                if abstained_count == len(claims) and len(claims) > 0:
                    warnings.append(f"Detector '{det_name}' abstained on all claims.")

        any_det_err = any(err_count > 0 for err_count in error_counts.values())
        extraction_fb = getattr(self.extractor, "last_extraction_fallback", False)
        extraction_err = getattr(self.extractor, "last_extraction_fallback_error", None)

        metadata = {
            "detectors_used": list(self.detectors.keys()),
            "retrieval_mode": retrieval_mode,
            "context_provided": context_provided,
            "context_zero_evidence": context_zero_evidence,
            "error_counts": error_counts,
            "claim_count": len(claim_verifications),
            "elapsed_times": elapsed,
            "extraction_fallback": extraction_fb,
            "extraction_fallback_error": extraction_err,
            "any_detector_error": any_det_err,
            "alternative_scores": {
                "mean": mean_score,
                "max": max_score,
                "noisy_or": noisy_or,
            },
            "warnings": warnings,
        }

        return HallucinationReport(
            question=question,
            response=response,
            claims=claim_verifications,
            overall_score=primary_score,
            hallucinated_spans=h_spans,
            supported_spans=s_spans,
            unverifiable_spans=u_spans,
            metadata=metadata,
        )
