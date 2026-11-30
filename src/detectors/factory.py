"""Detector factory for instantiating active verification modules."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple
import numpy as np

from src.config import AppConfig
from src.detectors.base import BaseDetector
from src.detectors.llm_judge import LLMJudgeDetector
from src.detectors.nli_detector import NLIDetector
from src.detectors.self_consistency import SelfConsistencyDetector
from src.llm.base import BaseLLMProvider
from src.models import Claim, ClaimVerdict


def build_detectors(
    config: AppConfig,
    llm_provider: BaseLLMProvider,
    nli_predict_fn: Optional[Callable[[list], np.ndarray]] = None,
    sample_scorer: Optional[Callable[[Claim, str], Tuple[ClaimVerdict, float]]] = None,
    self_consistency_cache_dir: Optional[str] = None,
) -> Dict[str, BaseDetector]:
    """Build and return a dictionary of enabled detectors keyed by their detector name.

    Args:
        config: Application configuration containing detector parameters.
        llm_provider: Active LLM provider for judge and self-consistency.
        nli_predict_fn: Optional injectable prediction function for NLI testing.
        sample_scorer: Optional injectable scoring function for self-consistency testing.
        self_consistency_cache_dir: Optional cache directory override for testing.

    Returns:
        Dict mapping detector name ('nli', 'llm_judge', 'self_consistency') to BaseDetector.
    """
    detectors: Dict[str, BaseDetector] = {}

    # 1. NLI Cross-Encoder Detector
    nli_instance: Optional[NLIDetector] = None
    if config.detectors.nli.enabled:
        nli_cfg = config.detectors.nli
        nli_instance = NLIDetector(
            model_name=nli_cfg.model_name,
            device=nli_cfg.device,
            batch_size=getattr(nli_cfg, "batch_size", 16),
            max_length=getattr(nli_cfg, "max_length", 512),
            max_evidence_chunks=getattr(nli_cfg, "max_evidence_chunks", None),
            thresholds=nli_cfg.thresholds,
            enabled=nli_cfg.enabled,
            judge_without_evidence=nli_cfg.judge_without_evidence,
            predict_fn=nli_predict_fn,
            relevance_threshold=getattr(nli_cfg, "relevance_threshold", None),
            web_relevance_threshold=getattr(nli_cfg, "web_relevance_threshold", 0.8),
            min_contradiction_similarity=getattr(nli_cfg, "min_contradiction_similarity", 0.60),
        )
        detectors["nli"] = nli_instance
    elif config.detectors.self_consistency.enabled and sample_scorer is None:
        nli_cfg = config.detectors.nli
        nli_instance = NLIDetector(
            model_name=nli_cfg.model_name,
            device=nli_cfg.device,
            batch_size=getattr(nli_cfg, "batch_size", 16),
            max_length=getattr(nli_cfg, "max_length", 512),
            max_evidence_chunks=getattr(nli_cfg, "max_evidence_chunks", None),
            thresholds=nli_cfg.thresholds,
            enabled=True,
            judge_without_evidence=nli_cfg.judge_without_evidence,
            predict_fn=nli_predict_fn,
            relevance_threshold=getattr(nli_cfg, "relevance_threshold", None),
            web_relevance_threshold=getattr(nli_cfg, "web_relevance_threshold", 0.8),
            min_contradiction_similarity=getattr(nli_cfg, "min_contradiction_similarity", 0.60),
        )

    # 2. LLM-as-a-Judge Detector
    if config.detectors.llm_judge.enabled:
        judge_cfg = config.detectors.llm_judge
        detectors["llm_judge"] = LLMJudgeDetector(
            llm_provider=llm_provider,
            enabled=judge_cfg.enabled,
            judge_without_evidence=judge_cfg.judge_without_evidence,
            temperature=judge_cfg.temperature,
        )

    # 3. SelfCheckGPT-style Self-Consistency Detector
    if config.detectors.self_consistency.enabled:
        sc_cfg = config.detectors.self_consistency
        cache_path = self_consistency_cache_dir or sc_cfg.cache_dir
        # Wire NLI instance as the default production scorer if sample_scorer is not overridden
        detectors["self_consistency"] = SelfConsistencyDetector(
            llm_provider=llm_provider,
            num_samples=sc_cfg.num_samples,
            temperature=sc_cfg.temperature,
            max_tokens=sc_cfg.max_tokens,
            consistency_threshold=sc_cfg.consistency_threshold,
            cache_dir=cache_path,
            enabled=sc_cfg.enabled,
            sample_scorer=sample_scorer,
            nli_detector=nli_instance,
            provider_name=getattr(llm_provider, "__class__", type(llm_provider)).__name__,
            model_name=sc_cfg.model or getattr(llm_provider, "model", "default"),
        )

    return detectors
