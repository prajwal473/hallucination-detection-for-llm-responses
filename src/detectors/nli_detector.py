"""NLI-based cross-encoder entailment and contradiction detector."""

from __future__ import annotations

import logging
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from src.config import NLIThresholds
from src.detectors.base import BaseDetector
from src.models import Claim, ClaimVerdict, DetectorResult, Evidence

logger = logging.getLogger(__name__)

# Process-level singleton cache for model, tokenizer, and label mapping keyed by (model_name, device)
_MODEL_CACHE: Dict[Tuple[str, str], Tuple[Any, Any, Dict[str, int]]] = {}
_CACHE_LOCK = threading.Lock()


class NLIDetector(BaseDetector):
    """Detects factual consistency using an NLI cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        batch_size: int = 16,
        max_length: int = 512,
        max_evidence_chunks: Optional[int] = None,
        thresholds: Optional[NLIThresholds] = None,
        enabled: bool = True,
        judge_without_evidence: bool = False,
        predict_fn: Optional[Callable[[List[Tuple[str, str]]], np.ndarray]] = None,
        id2label: Optional[Dict[int, str]] = None,
        tokenizer: Optional[Any] = None,
    ) -> None:
        super().__init__(
            name="nli",
            enabled=enabled,
            judge_without_evidence=judge_without_evidence,
        )
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.max_evidence_chunks = max_evidence_chunks
        self.thresholds = thresholds or NLIThresholds()
        self.predict_fn = predict_fn
        self.id2label = id2label
        self._tokenizer = tokenizer

        self._model = None
        self._load_lock = threading.Lock()
        self._label_mapping: Optional[Dict[str, int]] = (
            self._resolve_label_mapping(id2label) if id2label else None
        )

    def _resolve_label_mapping(self, id2label: Dict[int, str]) -> Dict[str, int]:
        """Dynamically map model labels to entailment, contradiction, and neutral indices.

        Raises:
            ValueError: If id2label cannot be fully resolved to all three target classes.
        """
        mapping: Dict[str, int] = {}
        for idx, label_name in id2label.items():
            clean = str(label_name).lower()
            if "entail" in clean:
                mapping["entailment"] = int(idx)
            elif "contra" in clean:
                mapping["contradiction"] = int(idx)
            elif "neutral" in clean:
                mapping["neutral"] = int(idx)

        required = {"entailment", "contradiction", "neutral"}
        if set(mapping.keys()) != required:
            missing = required - set(mapping.keys())
            raise ValueError(
                f"Model id2label ({id2label}) does not resolve to entailment, contradiction, and neutral. "
                f"Missing categories: {missing}. Resolved: {mapping}"
            )
        return mapping

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the process-level model and tokenizer cache."""
        with _CACHE_LOCK:
            _MODEL_CACHE.clear()

    def _load_model_and_tokenizer(self):
        if self._model is not None and self._tokenizer is not None and self._label_mapping is not None:
            return

        cache_key = (self.model_name, self.device)
        with _CACHE_LOCK:
            if cache_key in _MODEL_CACHE:
                cached_model, cached_tok, cached_mapping = _MODEL_CACHE[cache_key]
                self._model = cached_model
                self._tokenizer = self._tokenizer or cached_tok
                self._label_mapping = self._label_mapping or cached_mapping
                return

            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
            except ImportError as e:
                raise ImportError(
                    "transformers and torch are required for NLIDetector. "
                    "Install them with `pip install transformers torch`."
                ) from e

            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self._model is None:
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                self._model.eval()
                if self.device == "cuda" and torch.cuda.is_available():
                    self._model.to("cuda")

            id2label = getattr(self._model.config, "id2label", None) or {
                0: "contradiction", 1: "neutral", 2: "entailment"
            }
            if self._label_mapping is None:
                self._label_mapping = self._resolve_label_mapping(id2label)

            _MODEL_CACHE[cache_key] = (self._model, self._tokenizer, self._label_mapping)

    def _predict_batch(self, pairs: List[Tuple[str, str]]) -> np.ndarray:
        if self.predict_fn is not None:
            return self.predict_fn(pairs)

        self._load_model_and_tokenizer()

        all_probs: List[np.ndarray] = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            premises = [p[0] for p in batch]
            hypotheses = [p[1] for p in batch]

            # Truncate only the premise to 512 tokens while preserving hypothesis intact
            inputs = self._tokenizer(
                premises,
                hypotheses,
                truncation="only_first",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )

            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                if self.device == "cuda" and torch_mod.cuda.is_available() and isinstance(inputs, dict):
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                inference_ctx = getattr(torch_mod, "inference_mode", torch_mod.no_grad)
                with inference_ctx():
                    out = self._model(**inputs)
                    logits = getattr(out, "logits", out)
                    if hasattr(logits, "cpu"):
                        probs = torch_mod.softmax(logits, dim=-1).cpu().numpy()
                    else:
                        exp_l = np.exp(np.asarray(logits))
                        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            else:
                out = self._model(**inputs)
                logits = getattr(out, "logits", out)
                exp_l = np.exp(np.asarray(logits))
                probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

            all_probs.append(probs)

        return np.vstack(all_probs)

    def _verify(
        self,
        claim: Claim,
        evidence: List[Evidence],
        question: str = "",
    ) -> DetectorResult:
        if not evidence:
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={"p_entailment": 0.0, "p_contradiction": 0.0, "p_neutral": 1.0},
                explanation="No evidence available to evaluate claim.",
                error=False,
            )

        evidence_to_use = evidence[:self.max_evidence_chunks] if self.max_evidence_chunks else evidence
        pairs = [(e.text, claim.text) for e in evidence_to_use]
        probs = self._predict_batch(pairs)

        if self._label_mapping is None:
            if self.id2label:
                self._label_mapping = self._resolve_label_mapping(self.id2label)
            else:
                self._label_mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}

        ent_idx = self._label_mapping["entailment"]
        con_idx = self._label_mapping["contradiction"]
        neu_idx = self._label_mapping["neutral"]

        ent_probs = probs[:, ent_idx]
        con_probs = probs[:, con_idx]
        neu_probs = probs[:, neu_idx]

        max_ent = float(np.max(ent_probs))
        max_con = float(np.max(con_probs))
        mean_neu = float(np.mean(neu_probs))

        raw_scores = {
            "p_entailment": max_ent,
            "p_contradiction": max_con,
            "p_neutral": mean_neu,
        }

        if max_ent >= self.thresholds.entailment and max_ent > max_con:
            verdict = ClaimVerdict.SUPPORTED
            confidence = max_ent
            explanation = f"NLI cross-encoder found supporting evidence with probability {max_ent:.2f}."
        elif max_con >= self.thresholds.contradiction and max_con > max_ent:
            verdict = ClaimVerdict.CONTRADICTED
            confidence = max_con
            explanation = f"NLI cross-encoder found contradicting evidence with probability {max_con:.2f}."
        else:
            verdict = ClaimVerdict.UNVERIFIABLE
            confidence = max(0.0, 1.0 - max(max_ent, max_con))
            explanation = (
                f"NLI evidence is inconclusive (entailment={max_ent:.2f}, "
                f"contradiction={max_con:.2f}, neutral={mean_neu:.2f})."
            )

        return DetectorResult(
            detector_name=self.name,
            verdict=verdict,
            confidence=float(confidence),
            raw_scores=raw_scores,
            explanation=explanation,
            error=False,
        )
