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
        relevance_threshold: Optional[float] = None,
        web_relevance_threshold: float = 0.8,
        min_contradiction_similarity: float = 0.60,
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
        self.relevance_threshold = relevance_threshold
        self.web_relevance_threshold = web_relevance_threshold
        self.min_contradiction_similarity = min_contradiction_similarity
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

        # 1. Filter snippets by relevance threshold (for legacy chunk retrieval; sentence-level fact checking evaluates all top candidate sentences)
        is_sentence_level = any(getattr(ev, "section", None) is not None for ev in evidence)
        relevant_evidence_with_indices: List[Tuple[int, Evidence]] = []
        for orig_idx, ev in enumerate(evidence):
            if not is_sentence_level:
                threshold = self.relevance_threshold
                if threshold is None:
                    source_lower = getattr(ev, "source", "").lower()
                    is_web = any(source_lower.startswith(prefix) for prefix in ("wikipedia", "ddg", "web", "custom_search"))
                    threshold = self.web_relevance_threshold if is_web else 0.0

                ev_score = getattr(ev, "score", 0.0)
                if threshold > 0.0 and ev_score is not None and ev_score < threshold:
                    continue
            relevant_evidence_with_indices.append((orig_idx, ev))

        if not relevant_evidence_with_indices:
            return DetectorResult(
                detector_name=self.name,
                verdict=ClaimVerdict.UNVERIFIABLE,
                confidence=0.0,
                raw_scores={"p_entailment": 0.0, "p_contradiction": 0.0, "p_neutral": 1.0},
                explanation="No evidence met the retrieval relevance threshold.",
                error=False,
            )

        if self.max_evidence_chunks:
            relevant_evidence_with_indices = relevant_evidence_with_indices[:self.max_evidence_chunks]

        # 2. Evaluate each (evidence, claim) pair separately using the verification text
        hypothesis = claim.verification_text if hasattr(claim, "verification_text") else claim.text
        pairs = [(ev.text, hypothesis) for _, ev in relevant_evidence_with_indices]
        probs = self._predict_batch(pairs)

        if self._label_mapping is None:
            if self.id2label:
                self._label_mapping = self._resolve_label_mapping(self.id2label)
            else:
                self._label_mapping = {"contradiction": 0, "neutral": 1, "entailment": 2}

        ent_idx = self._label_mapping["entailment"]
        con_idx = self._label_mapping["contradiction"]
        neu_idx = self._label_mapping["neutral"]

        snippet_evals = []
        for i, (orig_idx, ev) in enumerate(relevant_evidence_with_indices):
            p_ent = float(probs[i, ent_idx])
            p_con = float(probs[i, con_idx])
            p_neu = float(probs[i, neu_idx])
            ev_url = getattr(ev, "url", None) or getattr(ev, "source", None) or ""
            snippet_evals.append({
                "orig_idx": orig_idx,
                "p_ent": p_ent,
                "p_con": p_con,
                "p_neu": p_neu,
                "score": getattr(ev, "score", 0.0),
                "text": ev.text,
                "url": ev_url,
                "section": getattr(ev, "section", None),
            })

        # 3. Decision rule:
        # Supported if any top sentence entails
        supporting = [
            s for s in snippet_evals
            if s["p_ent"] >= self.thresholds.entailment and s["p_ent"] > s["p_con"]
        ]

        if supporting:
            # Pick the highest entailment supporting snippet
            best_sup = max(supporting, key=lambda s: s["p_ent"])
            verdict = ClaimVerdict.SUPPORTED
            confidence = best_sup["p_ent"]
            deciding_idx = best_sup["orig_idx"]
            deciding_sentence = best_sup["text"]
            deciding_url = best_sup["url"]
            deciding_section = best_sup["section"]
            raw_scores = {
                "p_entailment": best_sup["p_ent"],
                "p_contradiction": best_sup["p_con"],
                "p_neutral": best_sup["p_neu"],
                "deciding_snippet_index": deciding_idx,
                "deciding_sentence": deciding_sentence,
                "deciding_url": deciding_url,
                "deciding_section": deciding_section,
            }
            if deciding_url:
                explanation = f"Supported by Wikipedia snippet {deciding_idx}: \"{deciding_sentence}\" ({deciding_url})"
            else:
                explanation = f"Supported by evidence snippet {deciding_idx}: \"{deciding_sentence}\""
        else:
            # Contradicted only if the most similar sentence (similarity above dev threshold) contradicts and none entails
            any_entailing = any(s["p_ent"] >= self.thresholds.entailment for s in snippet_evals)
            best_ranked = snippet_evals[0]
            sim_score = best_ranked["score"]

            if (
                not any_entailing
                and sim_score >= self.min_contradiction_similarity
                and best_ranked["p_con"] >= self.thresholds.contradiction
                and best_ranked["p_con"] > best_ranked["p_ent"]
            ):
                verdict = ClaimVerdict.CONTRADICTED
                confidence = best_ranked["p_con"]
                deciding_idx = best_ranked["orig_idx"]
                deciding_sentence = best_ranked["text"]
                deciding_url = best_ranked["url"]
                deciding_section = best_ranked["section"]
                raw_scores = {
                    "p_entailment": best_ranked["p_ent"],
                    "p_contradiction": best_ranked["p_con"],
                    "p_neutral": best_ranked["p_neu"],
                    "deciding_snippet_index": deciding_idx,
                    "deciding_sentence": deciding_sentence,
                    "deciding_url": deciding_url,
                    "deciding_section": deciding_section,
                }
                if deciding_url:
                    explanation = f"Contradicted by Wikipedia snippet {deciding_idx}: \"{deciding_sentence}\" ({deciding_url})"
                else:
                    explanation = f"Contradicted by evidence snippet {deciding_idx}: \"{deciding_sentence}\""
            else:
                verdict = ClaimVerdict.UNVERIFIABLE
                rep = snippet_evals[0]
                confidence = max(0.0, 1.0 - max(rep["p_ent"], rep["p_con"]))
                deciding_sentence = rep["text"]
                deciding_url = rep["url"]
                raw_scores = {
                    "p_entailment": rep["p_ent"],
                    "p_contradiction": rep["p_con"],
                    "p_neutral": rep["p_neu"],
                    "deciding_snippet_index": rep["orig_idx"],
                    "deciding_sentence": deciding_sentence,
                    "deciding_url": deciding_url,
                    "deciding_section": rep["section"],
                }
                if deciding_url:
                    explanation = f"Inconclusive Wikipedia evidence (e.g. \"{deciding_sentence}\" ({deciding_url})). Unverifiable = no evidence found, not false."
                else:
                    explanation = f"Inconclusive evidence (e.g. \"{deciding_sentence}\"). Unverifiable = no evidence found, not false."

        return DetectorResult(
            detector_name=self.name,
            verdict=verdict,
            confidence=float(confidence),
            raw_scores=raw_scores,
            explanation=explanation,
            error=False,
        )
