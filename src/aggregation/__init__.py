"""Score aggregation and calibration module."""

from src.aggregation.base import BaseAggregator
from src.aggregation.factory import get_aggregator
from src.aggregation.logistic_calibrator import LogisticCalibratorAggregator
from src.aggregation.weighted_ensemble import WeightedEnsembleAggregator

__all__ = [
    "BaseAggregator",
    "WeightedEnsembleAggregator",
    "LogisticCalibratorAggregator",
    "get_aggregator",
]
