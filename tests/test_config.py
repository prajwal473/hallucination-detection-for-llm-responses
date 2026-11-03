"""Unit tests for configuration loading and validation."""

import os
import pytest
from pydantic import ValidationError

from src.config import AggregationDecisionThresholds, AppConfig, load_config


def test_load_default_config():
    config = load_config()
    assert isinstance(config, AppConfig)
    assert config.detectors.nli.enabled is True
    assert config.detectors.nli.thresholds.entailment == 0.60
    assert config.detectors.nli.thresholds.contradiction == 0.50
    assert config.aggregation.method == "weighted_ensemble"
    assert "nli" in config.aggregation.default_weights
    assert "llm_judge" in config.aggregation.default_weights


def test_threshold_ordering_validation():
    with pytest.raises(ValidationError):
        # supported cutoff must be strictly less than contradicted cutoff
        AggregationDecisionThresholds(supported_cutoff=0.8, contradicted_cutoff=0.5)


def test_env_override(monkeypatch):
    monkeypatch.setenv("DEFAULT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    config = load_config()
    assert config.default_llm_provider == "openai"
    assert config.pipeline.log_level == "DEBUG"
