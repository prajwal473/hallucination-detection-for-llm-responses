"""Factory for score aggregators."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
from src.aggregation.base import BaseAggregator
from src.aggregation.weighted_ensemble import WeightedEnsembleAggregator
from src.config import AggregationConfig, AppConfig

logger = logging.getLogger(__name__)


def get_aggregator(
    config: Optional[AppConfig | AggregationConfig] = None,
) -> BaseAggregator:
    """Resolve and instantiate the configured score aggregator with fallback to weighted ensemble.

    Args:
        config: Application or aggregation configuration.

    Returns:
        BaseAggregator instance.
    """
    if config is None:
        agg_cfg = AggregationConfig()
    elif isinstance(config, AppConfig):
        agg_cfg = config.aggregation
    else:
        agg_cfg = config

    if agg_cfg.method == "logistic_regression":
        model_path = Path(agg_cfg.trained_model_path)
        if model_path.exists():
            try:
                from src.aggregation.logistic_calibrator import LogisticCalibratorAggregator
                return LogisticCalibratorAggregator.load(model_path)
            except Exception as e:
                logger.warning(
                    "Failed to load logistic calibrator from '%s' (%s). Falling back to weighted ensemble.",
                    model_path,
                    e,
                )
        else:
            logger.info(
                "Trained calibrator file '%s' does not exist yet. Using WeightedEnsembleAggregator.",
                model_path,
            )

    return WeightedEnsembleAggregator(
        default_weights=agg_cfg.default_weights,
        decision_thresholds=agg_cfg.decision_thresholds,
    )
