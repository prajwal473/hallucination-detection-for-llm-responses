"""Learned logistic regression score calibrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from src.aggregation.base import BaseAggregator
from src.config import AggregationDecisionThresholds
from src.models import ClaimVerdict, DetectorResult

logger = logging.getLogger(__name__)


class LogisticCalibratorAggregator(BaseAggregator):
    """Calibrator that maps multi-detector risks and voting flags to calibrated probabilities via Logistic Regression."""

    DEFAULT_DETECTORS = ("nli", "llm_judge", "self_consistency")

    def __init__(
        self,
        decision_thresholds: Optional[AggregationDecisionThresholds] = None,
        detectors: Optional[Tuple[str, ...]] = None,
        model: Optional[Any] = None,
    ) -> None:
        self.decision_thresholds = decision_thresholds or AggregationDecisionThresholds()
        self.detectors = detectors or self.DEFAULT_DETECTORS
        self._model = model
        self.is_fitted = model is not None

    @property
    def model(self) -> Any:
        if self._model is None:
            from sklearn.linear_model import LogisticRegression
            self._model = LogisticRegression(class_weight="balanced", max_iter=1000)
        return self._model

    @model.setter
    def model(self, value: Any) -> None:
        self._model = value

    def _extract_features(self, claim_results: Dict[str, DetectorResult]) -> np.ndarray:
        """Extract [2 * len(detectors)] feature vector: (risk, has_voted) per detector."""
        feats: List[float] = []
        for name in self.detectors:
            res = claim_results.get(name)
            if res is not None:
                risk, has_voted = self.convert_to_risk(res)
                feats.append(float(risk) if risk is not None else 0.5)
                feats.append(1.0 if has_voted else 0.0)
            else:
                feats.append(0.5)
                feats.append(0.0)
        return np.array(feats, dtype=np.float32)

    def fit(
        self,
        X: Union[List[Dict[str, DetectorResult]], np.ndarray],
        y: Union[List[int], np.ndarray],
    ) -> LogisticCalibratorAggregator:
        """Fit logistic regression on feature representations of detector results."""
        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], dict):
            X_mat = np.array([self._extract_features(cr) for cr in X])
        else:
            X_mat = np.asarray(X)

        y_vec = np.asarray(y)
        self.model.fit(X_mat, y_vec)
        self.is_fitted = True
        return self

    def predict_proba(self, X: Union[List[Dict[str, DetectorResult]], np.ndarray]) -> np.ndarray:
        """Predict class probabilities: array of shape (n_samples, 2) where column 1 is P(hallucinated)."""
        if not self.is_fitted:
            raise ValueError("LogisticCalibrator must be fitted before predict_proba can be called.")

        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], dict):
            X_mat = np.array([self._extract_features(cr) for cr in X])
        else:
            X_mat = np.asarray(X)

        return self.model.predict_proba(X_mat)

    def aggregate(
        self,
        claim_results: Dict[str, DetectorResult],
    ) -> Tuple[ClaimVerdict, float, str]:
        """Aggregate detector outputs using the trained logistic calibrator."""
        if not self.is_fitted:
            raise ValueError("Cannot aggregate using unfitted LogisticCalibrator.")

        feats = self._extract_features(claim_results).reshape(1, -1)
        score = float(self.predict_proba(feats)[0, 1])

        if score <= self.decision_thresholds.supported_cutoff:
            verdict = ClaimVerdict.SUPPORTED
        elif score >= self.decision_thresholds.contradicted_cutoff:
            verdict = ClaimVerdict.CONTRADICTED
        else:
            verdict = ClaimVerdict.UNVERIFIABLE

        explanation = (
            f"Logistic regression calibrated hallucination probability: {score:.2f} ({verdict.value})."
        )
        return (verdict, score, explanation)

    def save(self, path: Union[str, Path]) -> None:
        """Serialize trained calibrator to disk."""
        import joblib

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self.model,
                "is_fitted": self.is_fitted,
                "detectors": self.detectors,
                "thresholds": self.decision_thresholds.model_dump(),
            },
            target,
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> LogisticCalibratorAggregator:
        """Load trained calibrator from disk."""
        import joblib

        data = joblib.load(path)
        thresholds = AggregationDecisionThresholds(**data["thresholds"])
        instance = cls(decision_thresholds=thresholds, detectors=data["detectors"])
        instance.model = data["model"]
        instance.is_fitted = data["is_fitted"]
        return instance
