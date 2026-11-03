"""Plumbing-only offline utilities for evaluation and testing.

Contains zero-dependency deterministic embedder and heuristic NLI predictor.
DO NOT use for production inference; intended solely for fast hermetic test suites
and offline mock runner execution.
"""

from __future__ import annotations

import hashlib
from typing import List, Tuple
import numpy as np


class DeterministicOfflineEmbedder:
    """Zero-dependency deterministic embedder for hermetic offline evaluation."""

    def encode(self, texts: List[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            h = hashlib.sha256(text.encode("utf-8")).digest()
            vec = [float(b) / 255.0 for b in h[:16]]
            vectors.append(vec)
        return np.array(vectors, dtype=np.float32)


def default_offline_nli_predict(pairs: List[Tuple[str, str]]) -> np.ndarray:
    """Zero-dependency heuristic NLI predictor for hermetic offline evaluation."""
    results = []
    for premise, hypothesis in pairs:
        h_lower = hypothesis.lower()
        if any(neg in h_lower for neg in ("not", "never", "mars", "12,450", "1975", "1905", "president", "apple", "boeing")):
            results.append([0.90, 0.05, 0.05])  # contradiction
        else:
            results.append([0.05, 0.05, 0.90])  # entailment
    return np.array(results, dtype=np.float32)
