"""Unit tests for score aggregation, weighted ensembling, and logistic calibration."""

import numpy as np
import pytest

from src.aggregation.base import BaseAggregator
from src.aggregation.factory import get_aggregator
from src.aggregation.logistic_calibrator import LogisticCalibratorAggregator
from src.aggregation.weighted_ensemble import WeightedEnsembleAggregator
from src.config import AggregationConfig, AggregationDecisionThresholds
from src.models import ClaimVerdict, DetectorResult


def test_convert_to_risk_mapping():
    # 1. Supported: conf=1.0 -> risk=0.0; conf=0.8 -> risk=0.10
    res_sup_100 = DetectorResult(
        detector_name="d1", verdict=ClaimVerdict.SUPPORTED, confidence=1.0
    )
    risk, voted = BaseAggregator.convert_to_risk(res_sup_100)
    assert voted is True
    assert risk == 0.0

    res_sup_80 = DetectorResult(
        detector_name="d1", verdict=ClaimVerdict.SUPPORTED, confidence=0.8
    )
    risk, voted = BaseAggregator.convert_to_risk(res_sup_80)
    assert voted is True
    assert pytest.approx(risk, 0.01) == 0.10

    # 2. Contradicted: conf=1.0 -> risk=1.0; conf=0.8 -> risk=0.90
    res_con_100 = DetectorResult(
        detector_name="d2", verdict=ClaimVerdict.CONTRADICTED, confidence=1.0
    )
    risk, voted = BaseAggregator.convert_to_risk(res_con_100)
    assert voted is True
    assert risk == 1.0

    res_con_80 = DetectorResult(
        detector_name="d2", verdict=ClaimVerdict.CONTRADICTED, confidence=0.8
    )
    risk, voted = BaseAggregator.convert_to_risk(res_con_80)
    assert voted is True
    assert pytest.approx(risk, 0.01) == 0.90

    # 3. Unverifiable with conf > 0 -> 0.5 (neutral vote)
    res_unv_conf = DetectorResult(
        detector_name="d3", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.5
    )
    risk, voted = BaseAggregator.convert_to_risk(res_unv_conf)
    assert voted is True
    assert risk == 0.5

    # 4. Abstention: Unverifiable with conf=0 -> no vote
    res_abstain = DetectorResult(
        detector_name="d4", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.0
    )
    risk, voted = BaseAggregator.convert_to_risk(res_abstain)
    assert voted is False
    assert risk is None

    # 5. Error: error=True -> no vote
    res_err = DetectorResult(
        detector_name="d5", verdict=ClaimVerdict.SUPPORTED, confidence=1.0, error=True
    )
    risk, voted = BaseAggregator.convert_to_risk(res_err)
    assert voted is False
    assert risk is None


def test_weighted_ensemble_renormalization_on_abstention():
    # Weights: nli=0.4, judge=0.4, sc=0.2
    weights = {"nli": 0.40, "judge": 0.40, "sc": 0.20}
    aggregator = WeightedEnsembleAggregator(default_weights=weights)

    # NLI abstains (conf=0.0, Unverifiable).
    # Judge votes Supported (conf=1.0 -> risk=0.0)
    # SC votes Supported (conf=1.0 -> risk=0.0)
    # The weights for judge and sc are 0.4 and 0.2 (renormalized to 2/3 and 1/3)
    results = {
        "nli": DetectorResult(detector_name="nli", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.0),
        "judge": DetectorResult(detector_name="judge", verdict=ClaimVerdict.SUPPORTED, confidence=1.0),
        "sc": DetectorResult(detector_name="sc", verdict=ClaimVerdict.SUPPORTED, confidence=1.0),
    }

    verdict, score, explanation = aggregator.aggregate(results)
    assert verdict == ClaimVerdict.SUPPORTED
    assert score == 0.0
    assert "judge" in explanation
    assert "ABSTAINED" in explanation


def test_weighted_ensemble_all_abstain():
    aggregator = WeightedEnsembleAggregator()
    results = {
        "nli": DetectorResult(detector_name="nli", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.0),
        "judge": DetectorResult(detector_name="judge", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.0),
    }

    verdict, score, exp = aggregator.aggregate(results)
    assert verdict == ClaimVerdict.UNVERIFIABLE
    assert score == 0.50
    assert "No detector could judge this claim" in exp


def test_weighted_ensemble_threshold_boundaries():
    thresholds = AggregationDecisionThresholds(supported_cutoff=0.35, contradicted_cutoff=0.65)
    weights = {"det1": 1.0}
    aggregator = WeightedEnsembleAggregator(default_weights=weights, decision_thresholds=thresholds)

    # Exactly at boundary 0.35 -> Supported
    res_35 = {"det1": DetectorResult(detector_name="det1", verdict=ClaimVerdict.SUPPORTED, confidence=0.30)}
    # risk = 0.5 - 0.5*0.30 = 0.35
    v1, s1, _ = aggregator.aggregate(res_35)
    assert s1 == 0.35
    assert v1 == ClaimVerdict.SUPPORTED

    # Exactly at boundary 0.65 -> Contradicted
    res_65 = {"det1": DetectorResult(detector_name="det1", verdict=ClaimVerdict.CONTRADICTED, confidence=0.30)}
    # risk = 0.5 + 0.5*0.30 = 0.65
    v2, s2, _ = aggregator.aggregate(res_65)
    assert s2 == 0.65
    assert v2 == ClaimVerdict.CONTRADICTED

    # Neutral 0.50 -> Unverifiable
    res_50 = {"det1": DetectorResult(detector_name="det1", verdict=ClaimVerdict.UNVERIFIABLE, confidence=0.80)}
    v3, s3, _ = aggregator.aggregate(res_50)
    assert s3 == 0.50
    assert v3 == ClaimVerdict.UNVERIFIABLE


def test_logistic_calibrator_fit_save_load_round_trip(tmp_path):
    # Synthetic dataset
    X_train = [
        # Class 0 (Supported / low hallucination): nli low risk, judge low risk
        {
            "nli": DetectorResult(detector_name="nli", verdict=ClaimVerdict.SUPPORTED, confidence=0.9),
            "llm_judge": DetectorResult(detector_name="llm_judge", verdict=ClaimVerdict.SUPPORTED, confidence=0.9),
            "self_consistency": DetectorResult(detector_name="self_consistency", verdict=ClaimVerdict.SUPPORTED, confidence=0.8),
        },
        # Class 1 (Contradicted / high hallucination): nli high risk, judge high risk
        {
            "nli": DetectorResult(detector_name="nli", verdict=ClaimVerdict.CONTRADICTED, confidence=0.9),
            "llm_judge": DetectorResult(detector_name="llm_judge", verdict=ClaimVerdict.CONTRADICTED, confidence=0.9),
            "self_consistency": DetectorResult(detector_name="self_consistency", verdict=ClaimVerdict.CONTRADICTED, confidence=0.8),
        },
    ] * 10
    y_train = [0, 1] * 10

    calibrator = LogisticCalibratorAggregator()
    calibrator.fit(X_train, y_train)

    test_item = {
        "nli": DetectorResult(detector_name="nli", verdict=ClaimVerdict.CONTRADICTED, confidence=1.0),
        "llm_judge": DetectorResult(detector_name="llm_judge", verdict=ClaimVerdict.CONTRADICTED, confidence=1.0),
        "self_consistency": DetectorResult(detector_name="self_consistency", verdict=ClaimVerdict.CONTRADICTED, confidence=1.0),
    }

    verdict_orig, score_orig, _ = calibrator.aggregate(test_item)
    assert verdict_orig == ClaimVerdict.CONTRADICTED
    assert score_orig > 0.5

    # Save and load round-trip
    model_file = tmp_path / "test_calibrator.joblib"
    calibrator.save(model_file)
    assert model_file.exists()

    loaded = LogisticCalibratorAggregator.load(model_file)
    verdict_loaded, score_loaded, _ = loaded.aggregate(test_item)
    assert verdict_loaded == verdict_orig
    assert pytest.approx(score_loaded, 0.001) == score_orig


def test_aggregator_factory_fallback_when_model_missing(tmp_path):
    cfg = AggregationConfig(
        method="logistic_regression",
        trained_model_path=str(tmp_path / "non_existent_model.joblib"),
    )
    # When file doesn't exist, factory must gracefully fall back to WeightedEnsembleAggregator
    aggregator = get_aggregator(cfg)
    assert isinstance(aggregator, WeightedEnsembleAggregator)


def test_logistic_calibrator_predict_proba_shape():
    X_train = np.array([
        [0.1, 1.0, 0.1, 1.0, 0.2, 1.0],
        [0.9, 1.0, 0.9, 1.0, 0.8, 1.0],
    ] * 5)
    y_train = np.array([0, 1] * 5)
    calibrator = LogisticCalibratorAggregator()
    calibrator.fit(X_train, y_train)

    X_test = np.array([
        [0.1, 1.0, 0.1, 1.0, 0.2, 1.0],
        [0.9, 1.0, 0.9, 1.0, 0.8, 1.0],
        [0.5, 0.0, 0.5, 0.0, 0.5, 0.0],
    ])
    proba = calibrator.predict_proba(X_test)
    assert proba.shape == (3, 2)
    assert np.allclose(np.sum(proba, axis=1), 1.0)
