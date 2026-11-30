"""Configuration loader and schema validation for hallucination detection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

load_dotenv()


class LLMConfig(BaseModel):
    provider: str = Field(default="default")
    model: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=500, gt=0)
    max_requests_per_minute: Optional[int] = Field(
        default=None,
        description="Optional requests-per-minute throttle. None or <= 0 disables throttling.",
    )


class GlobalLLMConfig(BaseModel):
    max_requests_per_minute: Optional[int] = Field(
        default=None,
        description="Optional global requests-per-minute throttle (e.g. 15 for Gemini free tier).",
    )


class ClaimExtractionConfig(BaseModel):
    method: str = Field(default="llm")
    fallback_to_rule: bool = True
    max_claims: int = Field(default=20, gt=0)
    llm: LLMConfig = Field(default_factory=LLMConfig)


class RetrievalConfig(BaseModel):
    backend: Literal["faiss", "numpy"] = "faiss"
    top_k: int = Field(default=3, gt=0)
    chunk_size: int = Field(default=256, gt=0)
    chunk_overlap: int = Field(default=32, ge=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    allow_web_fallback: bool = True
    web_max_results: int = Field(default=3, gt=0)
    web_timeout: float = Field(default=10.0, gt=0)
    relevance_threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class NLIThresholds(BaseModel):
    entailment: float = Field(default=0.60, ge=0.0, le=1.0)
    contradiction: float = Field(default=0.50, ge=0.0, le=1.0)


class NLIDetectorConfig(BaseModel):
    enabled: bool = True
    model_name: str = "cross-encoder/nli-deberta-v3-small"
    device: str = "cpu"
    batch_size: int = Field(default=16, gt=0)
    max_length: int = Field(default=512, gt=0)
    max_evidence_chunks: Optional[int] = Field(default=None, gt=0)
    judge_without_evidence: bool = False
    thresholds: NLIThresholds = Field(default_factory=NLIThresholds)
    relevance_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    web_relevance_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    min_contradiction_similarity: float = Field(default=0.60, ge=0.0, le=1.0)


class LLMJudgeConfig(BaseModel):
    enabled: bool = True
    provider: str = "default"
    model: Optional[str] = None
    judge_without_evidence: bool = False
    temperature: float = 0.0
    max_tokens: int = 400


class SelfConsistencyConfig(BaseModel):
    enabled: bool = True
    provider: str = "default"
    model: Optional[str] = None
    num_samples: int = Field(default=3, ge=1, le=20)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=300, gt=0)
    cache_dir: str = ".cache/self_consistency"
    consistency_threshold: float = Field(default=0.60, ge=0.0, le=1.0)


class DetectorsConfig(BaseModel):
    nli: NLIDetectorConfig = Field(default_factory=NLIDetectorConfig)
    llm_judge: LLMJudgeConfig = Field(default_factory=LLMJudgeConfig)
    self_consistency: SelfConsistencyConfig = Field(default_factory=SelfConsistencyConfig)


class AggregationDecisionThresholds(BaseModel):
    supported_cutoff: float = Field(default=0.35, ge=0.0, le=1.0)
    contradicted_cutoff: float = Field(default=0.65, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_cutoff_order(self) -> AggregationDecisionThresholds:
        if self.supported_cutoff >= self.contradicted_cutoff:
            raise ValueError(
                f"supported_cutoff ({self.supported_cutoff}) must be strictly less than "
                f"contradicted_cutoff ({self.contradicted_cutoff})"
            )
        return self


class AggregationConfig(BaseModel):
    method: str = Field(default="weighted_ensemble")
    default_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "nli": 0.40,
            "llm_judge": 0.45,
            "self_consistency": 0.15,
        }
    )
    decision_thresholds: AggregationDecisionThresholds = Field(default_factory=AggregationDecisionThresholds)
    trained_model_path: str = "models/logistic_calibrator.joblib"


class PipelineMetaConfig(BaseModel):
    name: str = "Hallucination-Detection-Pipeline"
    version: str = "1.0.0"
    log_level: str = "INFO"
    overall_method: str = Field(default="mean", description="'mean', 'max', or 'noisy_or'")
    max_workers: int = Field(default=4, gt=0)


class EvalConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    verbalize_answers: bool = Field(
        default=True,
        description="Whether to verbalize short QA answers into self-contained declarative statements.",
    )


class ModelPricing(BaseModel):
    input_per_million: float = Field(default=0.0, ge=0.0)
    output_per_million: float = Field(default=0.0, ge=0.0)


class AppConfig(BaseModel):
    pipeline: PipelineMetaConfig = Field(default_factory=PipelineMetaConfig)
    default_llm_provider: str = Field(default="mock")
    llm: GlobalLLMConfig = Field(default_factory=GlobalLLMConfig)
    claim_extraction: ClaimExtractionConfig = Field(default_factory=ClaimExtractionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    detectors: DetectorsConfig = Field(default_factory=DetectorsConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    pricing: Dict[str, ModelPricing] = Field(default_factory=dict)


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    raw_dict: Dict[str, Any] = {}

    if config_path is None:
        default_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
        if default_path.exists():
            config_path = default_path

    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            content = yaml.safe_load(f)
            if isinstance(content, dict):
                raw_dict = content

    env_default_provider = os.getenv("DEFAULT_LLM_PROVIDER")
    if env_default_provider:
        raw_dict["default_llm_provider"] = env_default_provider

    env_log_level = os.getenv("LOG_LEVEL")
    if env_log_level:
        raw_dict.setdefault("pipeline", {})["log_level"] = env_log_level

    return AppConfig.model_validate(raw_dict)
