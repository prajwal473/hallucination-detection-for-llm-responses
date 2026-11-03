"""SelfCheckGPT-style self-consistency verification detector."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import threading
from typing import Callable, Dict, List, Optional, Tuple
from src.detectors.base import BaseDetector
from src.detectors.nli_detector import NLIDetector
from src.llm.base import BaseLLMProvider
from src.models import Claim, ClaimVerdict, DetectorResult, Evidence
from src.utils.text_utils import split_into_sentences

logger = logging.getLogger(__name__)


class SelfConsistencyDetector(BaseDetector):
    """Evaluates factual consistency by sampling multiple stochastic LLM responses and measuring consensus."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        num_samples: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
        consistency_threshold: float = 0.60,
        cache_dir: Optional[str] = ".cache/self_consistency",
        enabled: bool = True,
        sample_scorer: Optional[Callable[[Claim, str], Tuple[ClaimVerdict, float]]] = None,
        nli_detector: Optional[NLIDetector] = None,
        provider_name: str = "mock",
        model_name: str = "default",
        precomputed_samples: Optional[List[str]] = None,
    ) -> None:
        super().__init__(
            name="self_consistency",
            enabled=enabled,
            judge_without_evidence=True,
        )
        self.llm_provider = llm_provider
        self.num_samples = num_samples
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.consistency_threshold = consistency_threshold
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.sample_scorer = sample_scorer
        self.nli_detector = nli_detector or NLIDetector()
        self.provider_name = provider_name
        self.model_name = model_name
        self.precomputed_samples = precomputed_samples

        self._lock = threading.Lock()
        self._key_locks: Dict[str, threading.Lock] = {}
        self._memory_cache: Dict[str, List[str]] = {}

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def set_precomputed_samples(self, samples: Optional[List[str]]) -> None:
        """Inject precomputed stochastic samples to bypass calling LLM generation."""
        self.precomputed_samples = samples

    def _get_lock(self, key: str) -> threading.Lock:
        with self._lock:
            if key not in self._key_locks:
                self._key_locks[key] = threading.Lock()
            return self._key_locks[key]

    def _get_cache_key(self, question: str) -> str:
        key_content = (
            f"{self.provider_name}:{self.model_name}:{question.strip()}:"
            f"{self.num_samples}:{self.temperature}:{self.max_tokens}"
        )
        return hashlib.sha256(key_content.encode("utf-8")).hexdigest()

    def _get_samples(self, question: str) -> List[str]:
        if self.precomputed_samples is not None:
            return self.precomputed_samples

        cache_key = self._get_cache_key(question)
        key_lock = self._get_lock(cache_key)

        with key_lock:
            # 1. In-memory cache
            if cache_key in self._memory_cache:
                return self._memory_cache[cache_key]

            # 2. Disk cache
            cache_file = self.cache_dir / f"{cache_key}.json" if self.cache_dir else None
            if cache_file and cache_file.exists():
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        samples = json.load(f)
                        if isinstance(samples, list) and len(samples) > 0:
                            self._memory_cache[cache_key] = samples
                            return samples
                except Exception as e:
                    logger.warning("Failed to read self-consistency cache: %s", e)

            # 3. Generate samples via LLM provider
            samples = self.llm_provider.generate_samples(
                prompt=question,
                n=self.num_samples,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Do not cache empty sample lists
            if samples and len(samples) > 0:
                self._memory_cache[cache_key] = samples
                if cache_file:
                    try:
                        with open(cache_file, "w", encoding="utf-8") as f:
                            json.dump(samples, f)
                    except Exception as e:
                        logger.warning("Failed to write self-consistency cache: %s", e)

            return samples

    def _default_nli_score_sample(self, claim: Claim, sample_text: str) -> Tuple[ClaimVerdict, float]:
        """Default production scorer: splits sample into sentences and runs NLI evaluation."""
        sentences = [s[0] for s in split_into_sentences(sample_text)]
        if not sentences:
            sentences = [sample_text.strip()] if sample_text.strip() else []

        if not sentences:
            return (ClaimVerdict.UNVERIFIABLE, 0.0)

        evidences = [Evidence(text=s, source="sampled_sentence") for s in sentences]
        res = self.nli_detector.detect(claim, evidences)
        return (res.verdict, res.confidence)

    def _verify(
        self,
        claim: Claim,
        evidence: List[Evidence],
        question: str = "",
    ) -> DetectorResult:
        if self.precomputed_samples is None and (not question or not question.strip()):
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={},
                explanation="Self-consistency check requires a valid original question to generate samples.",
                error=False,
            )

        samples = self._get_samples(question)
        if not samples:
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={},
                explanation="No stochastic samples could be generated for the question.",
                error=False,
            )

        sample_verdicts: List[ClaimVerdict] = []
        sample_scores: List[float] = []

        scorer = self.sample_scorer or self._default_nli_score_sample

        for s in samples:
            verdict, score = scorer(claim, s)
            sample_verdicts.append(verdict)
            sample_scores.append(score)

        total_samples = len(samples)
        supported_count = sum(1 for v in sample_verdicts if v == ClaimVerdict.SUPPORTED)
        contradicted_count = sum(1 for v in sample_verdicts if v == ClaimVerdict.CONTRADICTED)

        support_fraction = supported_count / total_samples
        contra_fraction = contradicted_count / total_samples

        raw_scores = {
            "support_fraction": float(support_fraction),
            "contra_fraction": float(contra_fraction),
            "sample_scores": [float(s) for s in sample_scores],
        }

        if support_fraction >= self.consistency_threshold:
            verdict = ClaimVerdict.SUPPORTED
            confidence = support_fraction
            explanation = (
                f"High consensus across sampled generations: {supported_count}/{total_samples} "
                f"({support_fraction:.1%}) support this claim."
            )
        elif contra_fraction >= 0.50:
            verdict = ClaimVerdict.CONTRADICTED
            confidence = contra_fraction
            explanation = (
                f"Majority of sampled generations contradict this claim: "
                f"{contradicted_count}/{total_samples} ({contra_fraction:.1%}) contradiction rate."
            )
        else:
            verdict = ClaimVerdict.UNVERIFIABLE
            confidence = max(0.0, 1.0 - support_fraction)
            explanation = (
                f"Inconsistent across sampled generations ({supported_count}/{total_samples} supported, "
                f"threshold is {self.consistency_threshold:.1%})."
            )

        return DetectorResult(
            detector_name=self.name,
            verdict=verdict,
            confidence=float(confidence),
            raw_scores=raw_scores,
            explanation=explanation,
            error=False,
        )
