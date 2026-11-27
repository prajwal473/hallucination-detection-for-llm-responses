"""Evaluation runner for benchmarking hallucination detection across datasets.

Runs pipeline on benchmark examples, caches per-claim outputs in JSONL, trains/selects
thresholds, detector aggregation strategies, and ensemble alternatives on the dev split only,
evaluates on the held-out test split with bootstrap confidence intervals, and exports results.json and results.md.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from evaluation.benchmark_loaders import EvalExample, load_benchmark
from evaluation.metrics import (
    aggregate_claim_risks,
    compute_binary_metrics,
    compute_bootstrap_ci,
    compute_sentence_scores,
    find_optimal_threshold,
    format_metric,
    map_verdict_to_risk,
    score_record,
)
from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict
from src.aggregation.logistic_calibrator import LogisticCalibratorAggregator
from src.config import load_config
from src.detectors.factory import build_detectors
from src.llm.base import BaseLLMProvider, ProviderError
from src.llm.factory import get_llm_provider
from src.models import ClaimVerdict, DetectorResult, HallucinationReport
from src.pipeline import HallucinationDetector

logger = logging.getLogger(__name__)


def resolve_model_name(provider: str, model_arg: Optional[str] = None, config: Optional[Any] = None) -> str:
    """Resolve model identity with precedence: CLI flag > ENV VAR > config/default."""
    if model_arg and model_arg.strip():
        return model_arg.strip()

    p = provider.lower()
    if p == "openai":
        env_val = os.environ.get("OPENAI_MODEL")
        if env_val and env_val.strip():
            return env_val.strip()
        if config and hasattr(config, "claim_extraction") and config.claim_extraction.llm.model:
            return config.claim_extraction.llm.model
        return "gpt-4o-mini"
    elif p == "anthropic":
        env_val = os.environ.get("ANTHROPIC_MODEL")
        if env_val and env_val.strip():
            return env_val.strip()
        if config and hasattr(config, "claim_extraction") and config.claim_extraction.llm.model:
            return config.claim_extraction.llm.model
        return "claude-haiku-5-5"
    elif p == "gemini":
        env_val = os.environ.get("GEMINI_MODEL")
        if env_val and env_val.strip():
            return env_val.strip()
        if config and hasattr(config, "claim_extraction") and config.claim_extraction.llm.model:
            return config.claim_extraction.llm.model
        raise ValueError(
            "GEMINI_MODEL environment variable or --model flag must be set for Gemini provider. "
            "No default model is assumed. Please set GEMINI_MODEL."
        )
    elif p == "hf_local":
        env_val = os.environ.get("HF_MODEL_NAME")
        if env_val and env_val.strip():
            return env_val.strip()
        if config and hasattr(config, "claim_extraction") and config.claim_extraction.llm.model:
            return config.claim_extraction.llm.model
        return "Qwen/Qwen2.5-0.5B-Instruct"
    elif p == "none":
        return "none"
    else:  # mock
        return "default"


def estimate_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_config: Optional[Dict[str, Any]] = None,
) -> Optional[float]:
    """Calculate estimated cost in USD based on config.pricing table.

    Returns None ('unknown') if model is not configured in pricing table or table is empty.
    """
    if not pricing_config:
        return None

    model_key = model.lower()
    matched = None
    for k, p in pricing_config.items():
        if k.lower() in model_key or model_key in k.lower():
            matched = p
            break

    if matched is None:
        return None

    if isinstance(matched, dict):
        in_price = float(matched.get("input_per_million", 0.0))
        out_price = float(matched.get("output_per_million", 0.0))
    else:
        in_price = float(getattr(matched, "input_per_million", 0.0))
        out_price = float(getattr(matched, "output_per_million", 0.0))

    cost = (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
    return round(cost, 6)


class CallBudgetExceededException(BaseException):
    """Raised when the maximum LLM call budget is reached.

    Derives from BaseException so generic 'except Exception:' handlers in
    detectors, extractors, and retries cannot swallow it.
    """
    pass


class CallCountingLLMProvider(BaseLLMProvider):
    """Thread-safe wrapper that counts calls, tracks token usage, and enforces hard budget limits.

    Cost accounting convention:
      - generate: 1 API call
      - generate_structured: 1 API call
      - generate_samples:
          * Anthropic and HF providers loop internally making N distinct HTTP requests -> counted as N calls.
          * OpenAI supports batched sampling in a single API call (n=n) -> counted as 1 call.
          * Mock simulates single-request dispatch -> counted as 1 call.

    Note on retries:
      Provider-internal retries (e.g. exponential backoff on HTTP 429/5xx) are handled inside
      the provider and are not counted as separate pipeline calls in total_calls.
      Only top-level invocations by the evaluation pipeline are tracked.
    """

    def __init__(self, provider: BaseLLMProvider, max_calls: Optional[int] = None) -> None:
        self.provider = provider
        self.total_calls: int = 0
        self.max_calls = max_calls
        self._lock = threading.Lock()
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.has_tracked_tokens: bool = False

    @property
    def last_token_usage(self) -> Optional[Dict[str, int]]:
        return getattr(self.provider, "last_token_usage", None)

    def _increment_and_check(self, calls: int = 1) -> None:
        with self._lock:
            if self.max_calls is not None and self.total_calls >= self.max_calls:
                raise CallBudgetExceededException(
                    f"LLM call budget exceeded: {self.total_calls} >= {self.max_calls}"
                )
            self.total_calls += calls
            if self.max_calls is not None and self.total_calls > self.max_calls:
                raise CallBudgetExceededException(
                    f"LLM call budget exceeded: {self.total_calls} > {self.max_calls}"
                )

    def _accumulate_tokens(self) -> None:
        usage = getattr(self.provider, "last_token_usage", None)
        if isinstance(usage, dict):
            with self._lock:
                self.has_tracked_tokens = True
                self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.total_completion_tokens += int(usage.get("completion_tokens", 0))

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        self._increment_and_check(1)
        res = self.provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._accumulate_tokens()
        return res

    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        p_name = getattr(self.provider, "__class__", type(self.provider)).__name__.lower()
        if "anthropic" in p_name or "hf" in p_name:
            calls = n
        else:
            calls = 1
        self._increment_and_check(calls)
        res = self.provider.generate_samples(
            prompt=prompt,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._accumulate_tokens()
        return res

    def generate_structured(
        self,
        prompt: str,
        response_model: Any,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> Any:
        self._increment_and_check(1)
        res = self.provider.generate_structured(
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._accumulate_tokens()
        return res


def extract_detector_claim_risks(report: HallucinationReport) -> Dict[str, List[float]]:
    """Extract list of valid non-abstaining claim risks per detector using unified map_verdict_to_risk."""
    detectors = report.metadata.get("detectors_used", ["nli", "llm_judge", "self_consistency"])
    detector_risks: Dict[str, List[float]] = {d: [] for d in detectors}

    for cv in report.claims:
        for det_name in detectors:
            det_res = cv.detector_results.get(det_name)
            if det_res is not None:
                risk = map_verdict_to_risk(det_res.verdict, det_res.confidence, error=det_res.error)
                if risk is not None:
                    detector_risks[det_name].append(risk)

    return detector_risks


def extract_detector_response_scores(
    report: HallucinationReport,
    chosen_aggregations: Optional[Dict[str, str]] = None,
) -> Dict[str, Optional[float]]:
    """Compute response-level score per detector using unified score_record."""
    claim_risks = extract_detector_claim_risks(report)
    record = {"claim_risks": claim_risks, "report": report.model_dump(), "detector_scores": {}}
    scores, _ = score_record(record, detector_aggs=chosen_aggregations, ensemble_agg="mean")
    return scores


def is_oom_error(e: Any) -> bool:
    """Check if an exception, object, or error message represents an out-of-memory condition."""
    if isinstance(e, MemoryError):
        return True
    msg = str(e).lower()
    oom_phrases = (
        "memoryerror",
        "out of memory",
        "outofmemory",
        "paging file is too small",
        "os error 1455",
        "cuda oom",
        "ran out of memory",
        "insufficient memory",
    )
    if any(phrase in msg for phrase in oom_phrases):
        return True
    cls_name = getattr(e, "__class__", type(e)).__name__.lower()
    if "outofmemory" in cls_name or "memoryerror" in cls_name:
        return True
    return False


def is_record_incomplete(record: Dict[str, Any]) -> bool:
    """Determine if an evaluation record is incomplete and should be excluded from metrics.

    An example is marked incomplete if:
      - It explicitly encountered an execution error or has status == 'incomplete'
      - Context was provided, but every claim got zero evidence
      - Context zero evidence flag was recorded in report metadata
      - Any detector reported an error on any claim or extraction fell back
    """
    if record.get("error") is not None or record.get("status") == "incomplete":
        return True

    ctx = record.get("context", "")
    has_ctx = bool(ctx and str(ctx).strip())
    rep = record.get("report") or {}
    claims = rep.get("claims", [])
    if has_ctx and claims and all(len(c.get("evidence", [])) == 0 for c in claims):
        return True

    meta = rep.get("metadata") or {}
    if meta.get("context_zero_evidence") or meta.get("extraction_fallback") or meta.get("any_detector_error"):
        return True

    for c in claims:
        for det_res in c.get("detector_results", {}).values():
            is_err = det_res.get("error", False) if isinstance(det_res, dict) else getattr(det_res, "error", False)
            if is_err:
                return True

    return False


def split_dev_test(
    examples: Sequence[EvalExample],
    dev_fraction: float = 0.3,
    seed: int = 42,
) -> Tuple[List[EvalExample], List[EvalExample]]:
    """Partition examples into disjoint dev and test splits strictly by group_id."""
    if not examples:
        return [], []

    group_map: Dict[str, List[EvalExample]] = {}
    for ex in examples:
        gid = ex.group_id if ex.group_id else ex.id
        group_map.setdefault(gid, []).append(ex)

    unique_gids = sorted(list(group_map.keys()))
    rng = random.Random(seed)
    rng.shuffle(unique_gids)

    n_dev_groups = max(1, int(round(len(unique_gids) * dev_fraction)))
    dev_gids = set(unique_gids[:n_dev_groups])
    test_gids = set(unique_gids[n_dev_groups:])

    dev: List[EvalExample] = []
    test: List[EvalExample] = []
    for gid in dev_gids:
        dev.extend(group_map[gid])
    for gid in test_gids:
        test.extend(group_map[gid])

    rng.shuffle(dev)
    rng.shuffle(test)

    dev_groups = {e.group_id or e.id for e in dev}
    test_groups = {e.group_id or e.id for e in test}
    assert len(dev_groups & test_groups) == 0, "Dev and test splits must share zero group IDs!"

    return dev, test


class EvaluationRunner:
    """Orchestrates end-to-end benchmark evaluation, caching, training, and reporting."""

    def __init__(
        self,
        dataset: str = "halueval_qa",
        max_examples: int = 100,
        seed: int = 42,
        provider: str = "mock",
        model: Optional[str] = None,
        config_path: Optional[str] = None,
        split_dev_fraction: float = 0.3,
        out_dir: str = "evaluation_results",
        resume: bool = True,
        use_fixtures: bool = False,
        dry_run: bool = False,
        pipeline: Optional[HallucinationDetector] = None,
        embedder: Optional[Any] = None,
        nli_predict_fn: Optional[Any] = None,
        max_llm_calls: Optional[int] = None,
        no_self_consistency: bool = False,
        no_judge: bool = False,
    ) -> None:
        self.dataset = dataset
        self.max_examples = max_examples
        self.seed = seed
        self.provider_name = provider
        self.config_path = config_path
        self.split_dev_fraction = split_dev_fraction
        self.resume = resume
        self.use_fixtures = use_fixtures
        self.dry_run = dry_run
        self.max_llm_calls = max_llm_calls
        self.no_self_consistency = no_self_consistency
        self.no_judge = no_judge
        self.is_partial: bool = False

        # Load pipeline configuration
        self.config = load_config(config_path)
        self.config.default_llm_provider = provider
        self.config.retrieval.backend = "numpy"

        # Evaluation runner NLI resource constraints: cap evidence to top 1 chunk, batch_size=1, max_length=256
        self.config.detectors.nli.batch_size = 1
        self.config.detectors.nli.max_length = 256
        self.config.detectors.nli.max_evidence_chunks = 1

        if provider == "none":
            self.config.claim_extraction.method = "rule"
            self.config.detectors.llm_judge.enabled = False
            self.config.detectors.self_consistency.enabled = False
        if no_self_consistency:
            self.config.detectors.self_consistency.enabled = False
        if no_judge:
            self.config.detectors.llm_judge.enabled = False
        if getattr(self.config.llm, "max_requests_per_minute", None) and self.config.llm.max_requests_per_minute > 0:
            self.config.pipeline.max_workers = 1

        # Resolve model name with strict precedence: CLI flag > ENV VAR > config/default
        self.model_name = resolve_model_name(provider=provider, model_arg=model, config=self.config)
        self.model_slug = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", self.model_name)

        # Output directory namespaced by provider and resolved model
        self.out_dir = Path(out_dir) / dataset / f"{provider}_{self.model_slug}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_path = self.out_dir / "outputs.jsonl"
        self.results_json_path = self.out_dir / "results.json"
        self.results_md_path = self.out_dir / "results.md"

        # Compute deterministic configuration fingerprint
        config_json = self.config.model_dump_json()
        self.config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()[:12]
        self.fingerprint = {
            "dataset": self.dataset,
            "seed": self.seed,
            "max_examples": self.max_examples,
            "split_dev_fraction": self.split_dev_fraction,
            "provider": self.provider_name,
            "model": self.model_name,
            "use_fixtures": bool(self.use_fixtures),
            "data_source": "fixture" if self.use_fixtures else "hf",
            "verbalize_answers": bool(getattr(self.config.eval, "verbalize_answers", True)),
            "config_hash": self.config_hash,
        }

        # If dry run is requested, do not construct provider or verify API keys
        if self.dry_run:
            self.counting_llm = None
            self.pipeline = None
            return

        # Verify resume cache if present: fail fast with error on fingerprint mismatch (no overwrite)
        if self.resume and self.outputs_path.exists():
            self._load_cached_outputs()

        # Strict provider initialization: never silently fall back to mock when non-mock is requested
        allow_mock = (provider == "mock")
        rpm = getattr(self.config.llm, "max_requests_per_minute", None)
        base_llm = get_llm_provider(
            provider,
            model=self.model_name,
            allow_mock_fallback=allow_mock,
            max_requests_per_minute=rpm,
        )
        self.counting_llm = CallCountingLLMProvider(base_llm, max_calls=max_llm_calls)

        # Configure embedder and offline NLI prediction:
        if embedder is not None:
            self.embedder = embedder
        elif self.provider_name == "mock":
            self.embedder = DeterministicOfflineEmbedder()
        else:
            self.embedder = None

        if nli_predict_fn is not None:
            self.nli_predict_fn = nli_predict_fn
        elif self.provider_name == "mock":
            self.nli_predict_fn = default_offline_nli_predict
        else:
            self.nli_predict_fn = None

        if pipeline is not None:
            self.pipeline = pipeline
        else:
            mock_scorer = None
            if self.provider_name == "mock":
                from src.models import ClaimVerdict
                mock_scorer = lambda c, s: (
                    ClaimVerdict.SUPPORTED if any(w in s.lower() for w in c.text.lower().split() if len(w) > 3)
                    else ClaimVerdict.UNVERIFIABLE,
                    0.85
                )

            self.detectors = build_detectors(
                self.config,
                self.counting_llm,
                nli_predict_fn=self.nli_predict_fn,
                sample_scorer=mock_scorer,
            )

            def custom_retriever_factory(config=None, context=None):
                if self.provider_name == "mock":
                    if context and context.strip():
                        from src.retrieval.faiss_retriever import FAISSRetriever
                        r = FAISSRetriever(
                            embedder=self.embedder or DeterministicOfflineEmbedder(),
                            force_numpy=True,
                        )
                        r.index_context(context)
                        return r
                    from src.retrieval.base import NullRetriever
                    return NullRetriever()
                from src.retrieval.factory import get_retriever
                return get_retriever(config=config, context=context, embedder=self.embedder)

            self.pipeline = HallucinationDetector(
                config=self.config,
                llm_provider=self.counting_llm,
                retriever_factory=custom_retriever_factory,
                detectors=self.detectors,
            )

        # Enforce NLI constraints on instantiated detectors if present
        if hasattr(self, "detectors") and "nli" in self.detectors:
            self.detectors["nli"].batch_size = 1
            self.detectors["nli"].max_length = 256
            self.detectors["nli"].max_evidence_chunks = 1
        elif self.pipeline is not None and hasattr(self.pipeline, "detectors") and "nli" in self.pipeline.detectors:
            self.pipeline.detectors["nli"].batch_size = 1
            self.pipeline.detectors["nli"].max_length = 256
            self.pipeline.detectors["nli"].max_evidence_chunks = 1

    def _load_cached_outputs(self) -> Dict[str, Dict[str, Any]]:
        cached: Dict[str, Dict[str, Any]] = {}
        if not self.outputs_path.exists():
            return cached

        try:
            with open(self.outputs_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
        except Exception as e:
            raise ValueError(
                f"Error reading existing cache file '{self.outputs_path}': {e}. "
                "Refusing to resume or silently restart. Run with --no-resume to recompute from scratch."
            )

        if not lines:
            return cached

        # Check fingerprint of EVERY record on resume and refuse records without one
        for line_num, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except Exception as e:
                raise ValueError(
                    f"Invalid JSON record at line {line_num} in '{self.outputs_path}': {e}. "
                    "Refusing to resume or overwrite outputs.jsonl. Run with --no-resume to recompute from scratch."
                )

            rec_fp = record.get("fingerprint")
            if rec_fp is None:
                raise ValueError(
                    f"Record '{record.get('id', f'line_{line_num}')}' in '{self.outputs_path}' is missing a run fingerprint. "
                    "Refusing to resume or overwrite outputs.jsonl. Run with --no-resume to recompute from scratch."
                )

            mismatches = []
            for k, v in self.fingerprint.items():
                if rec_fp.get(k) != v:
                    mismatches.append(f"  • {k}: current={v!r} vs cached={rec_fp.get(k)!r}")

            if mismatches:
                diff_str = "\n".join(mismatches)
                raise ValueError(
                    f"Run fingerprint mismatch on resume for '{self.outputs_path}' at record '{record.get('id')}'!\n"
                    f"Differences:\n{diff_str}\n\n"
                    f"Refusing to resume or overwrite existing outputs.jsonl. "
                    f"Run with --no-resume to recompute from scratch or specify a different --out-dir."
                )

            if is_record_incomplete(record):
                # Incomplete examples must not be treated as cached successes; re-run them!
                continue
            cached[record["id"]] = record

        return cached

    def run_pipeline_on_dataset(
        self,
        dev_examples: List[EvalExample],
        test_examples: List[EvalExample],
    ) -> List[Dict[str, Any]]:
        """Run detector pipeline on all examples with per-claim caching and resume support."""
        cached_records = self._load_cached_outputs() if self.resume else {}
        records: List[Dict[str, Any]] = []
        consecutive_oom_count = 0

        # Requirement 3: Shuffle dev+test with the seed so a budget stop leaves both splits populated
        rng = random.Random(self.seed)
        all_items: List[Tuple[str, EvalExample]] = [("dev", e) for e in dev_examples] + [("test", e) for e in test_examples]
        rng.shuffle(all_items)

        with open(self.outputs_path, "a" if self.resume else "w", encoding="utf-8") as f_out:
            for split, example in all_items:
                # Recompute splits every run: always use freshly computed split
                if example.id in cached_records:
                    rec = dict(cached_records[example.id])
                    rec["split"] = split  # Recomputed split
                    records.append(rec)
                    continue

                if self.max_llm_calls is not None and self.counting_llm.total_calls >= self.max_llm_calls:
                    logger.warning(
                        "LLM call budget limit reached (%d calls). Stopping pipeline.",
                        self.counting_llm.total_calls,
                    )
                    self.is_partial = True
                    break

                t0 = time.time()
                calls_before = self.counting_llm.total_calls
                report = None
                error_msg = None

                try:
                    report = self.pipeline.run(
                        question=example.question,
                        response=example.response,
                        context=example.context,
                        precomputed_samples=example.precomputed_samples,
                    )
                except CallBudgetExceededException:
                    logger.warning("Call budget exhausted mid-example. Discarding in-progress record.")
                    self.is_partial = True
                    break
                except ProviderError:
                    raise
                except Exception as e:
                    error_msg = str(e)
                    logger.error("Error evaluating example '%s': %s", example.id, e)

                # Check if this example had an out-of-memory error from a detector or pipeline
                example_had_oom = False
                if error_msg is not None and is_oom_error(error_msg):
                    example_had_oom = True
                elif report is not None:
                    for cv in report.claims:
                        for det_res in cv.detector_results.values():
                            if getattr(det_res, "error", False):
                                expl = getattr(det_res, "explanation", "")
                                if is_oom_error(expl):
                                    example_had_oom = True
                                    break
                        if example_had_oom:
                            break

                if example_had_oom:
                    consecutive_oom_count += 1
                    if consecutive_oom_count > 3:
                        raise RuntimeError("repeated memory failure: free RAM or increase the paging file")
                else:
                    consecutive_oom_count = 0

                elapsed = time.time() - t0
                calls_used = self.counting_llm.total_calls - calls_before

                if report is not None:
                    claim_risks = extract_detector_claim_risks(report)
                    report_dict = report.model_dump()
                else:
                    claim_risks = {}
                    report_dict = None

                initial_scores, _ = score_record(
                    {"claim_risks": claim_risks, "report": report_dict, "detector_scores": {}},
                    detector_aggs=None,
                    ensemble_agg="mean",
                )

                is_incomplete = False
                if report is None or error_msg is not None:
                    is_incomplete = True
                else:
                    meta = report.metadata or {}
                    has_det_err = meta.get("any_detector_error", False)
                    for cv in report.claims:
                        for det_res in cv.detector_results.values():
                            if getattr(det_res, "error", False):
                                has_det_err = True
                                break
                    # Mark any record with a detector error as incomplete
                    if has_det_err or meta.get("extraction_fallback") or meta.get("context_zero_evidence"):
                        is_incomplete = True

                    # Any example where context was provided but every claim got zero evidence must be marked incomplete
                    has_context = bool(example.context and str(example.context).strip())
                    if has_context and report.claims and all(len(cv.evidence) == 0 for cv in report.claims):
                        is_incomplete = True

                record = {
                    "id": example.id,
                    "group_id": example.group_id or example.id,
                    "split": split,
                    "label": example.label,
                    "question": example.question,
                    "response": example.response,
                    "context": example.context,
                    "claim_labels": example.claim_labels,
                    "sentence_spans": example.sentence_spans,
                    "elapsed_sec": elapsed,
                    "llm_calls": calls_used,
                    "error": error_msg,
                    "status": "incomplete" if is_incomplete else "complete",
                    "fingerprint": self.fingerprint,
                    "detector_scores": initial_scores,
                    "claim_risks": claim_risks,
                    "report": report_dict,
                }

                f_out.write(json.dumps(record) + "\n")
                f_out.flush()
                records.append(record)

                # Free memory between examples
                gc.collect()

        gc.collect()
        return records

    def select_detector_aggregations(
        self,
        dev_records: List[Dict[str, Any]],
    ) -> Dict[str, str]:
        """Select best response aggregation (mean, max, or noisy_or) per detector on the dev split."""
        detectors = ["nli", "llm_judge", "self_consistency"]
        candidate_methods = ["mean", "max", "noisy_or"]
        chosen: Dict[str, str] = {}

        for det in detectors:
            best_method = "mean"
            best_auroc = -1.0

            for method in candidate_methods:
                scores: List[float] = []
                labels: List[int] = []
                for r in dev_records:
                    if is_record_incomplete(r):
                        continue
                    rec_scores, _ = score_record(r, detector_aggs={det: method}, ensemble_agg="mean")
                    s = rec_scores.get(det)
                    if s is not None:  # Exclude abstentions
                        scores.append(s)
                        labels.append(r["label"])

                if len(np.unique(labels)) >= 2:
                    auroc = float(roc_auc_score(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)))
                    if auroc > best_auroc:
                        best_auroc = auroc
                        best_method = method

            chosen[det] = best_method
            dev_auroc_display = f"{best_auroc:.3f}" if best_auroc >= 0.0 else "n/a"
            print(f"[Detector Aggregation Selection] {det}: CHOSEN '{best_method}' (Dev AUROC: {dev_auroc_display})")

        return chosen

    def select_ensemble_aggregation(
        self,
        dev_records: List[Dict[str, Any]],
        chosen_detector_aggs: Dict[str, str],
    ) -> str:
        """Select best alternative score (mean, max, or noisy_or) for weighted ensemble on dev split."""
        active_detectors = [
            d for d in ["nli", "llm_judge", "self_consistency"]
            if getattr(getattr(self.config.detectors, d, None), "enabled", True)
        ]
        if len(active_detectors) < 2:
            print(f"[Ensemble Aggregation Selection] Fewer than 2 active detectors ({active_detectors}). Skipping ensemble aggregation selection.")
            return "mean"

        candidate_aggs = ["mean", "max", "noisy_or"]
        best_agg = "mean"
        best_auroc = -1.0

        for agg in candidate_aggs:
            scores: List[float] = []
            labels: List[int] = []
            for r in dev_records:
                if is_record_incomplete(r):
                    continue
                rec_scores, _ = score_record(r, detector_aggs=chosen_detector_aggs, ensemble_agg=agg)
                s = rec_scores.get("weighted_ensemble")
                if s is not None:
                    scores.append(s)
                    labels.append(r["label"])

            if len(np.unique(labels)) >= 2:
                auroc = float(roc_auc_score(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)))
                if auroc > best_auroc:
                    best_auroc = auroc
                    best_agg = agg

        ens_auroc_display = f"{best_auroc:.3f}" if best_auroc >= 0.0 else "n/a"
        print(f"[Ensemble Aggregation Selection] weighted_ensemble: CHOSEN '{best_agg}' (Dev AUROC: {ens_auroc_display})")
        return best_agg

    def train_and_select_calibrator(
        self,
        dev_records: List[Dict[str, Any]],
        chosen_detector_aggs: Dict[str, str],
        chosen_ensemble_agg: str,
    ) -> Tuple[str, LogisticCalibratorAggregator, float]:
        """Train response-level logistic calibrator on dev split using GroupKFold on group_id."""
        calibrator = LogisticCalibratorAggregator(
            decision_thresholds=self.config.aggregation.decision_thresholds
        )

        active_detectors = [
            d for d in ["nli", "llm_judge", "self_consistency"]
            if getattr(getattr(self.config.detectors, d, None), "enabled", True)
        ]
        if len(active_detectors) < 2:
            chosen = "NLI-only" if active_detectors == ["nli"] else (active_detectors[0] if active_detectors else "none")
            print(f"[Calibrator Selection] Fewer than 2 active detectors ({active_detectors}). Skipping calibrator selection.")
            return chosen, calibrator, 0.5

        valid_dev = [r for r in dev_records if not is_record_incomplete(r)]
        X_list = []
        y_list = []
        groups = []
        ens_scores = []

        for r in valid_dev:
            scores, feats = score_record(r, detector_aggs=chosen_detector_aggs, ensemble_agg=chosen_ensemble_agg)
            X_list.append(feats)
            y_list.append(r["label"])
            groups.append(r["group_id"])
            ens_scores.append(scores.get("weighted_ensemble", 0.5))

        y_dev = np.asarray(y_list, dtype=int)
        unique_classes = np.unique(y_dev)
        unique_groups = list(set(groups))

        ensemble_dev_auroc = 0.5
        if len(unique_classes) >= 2:
            try:
                ensemble_dev_auroc = compute_binary_metrics(y_dev, ens_scores)["auroc"]
            except Exception:
                ensemble_dev_auroc = 0.5

        if len(X_list) < 6 or len(unique_classes) < 2 or len(unique_groups) < 2:
            print("[Calibrator Selection] Insufficient dev records or groups. Defaulting to weighted ensemble.")
            return "weighted_ensemble", calibrator, ensemble_dev_auroc

        X = np.array(X_list)
        y = np.array(y_list)

        n_splits = min(5, len(unique_groups))
        cv = GroupKFold(n_splits=n_splits)
        cv_aurocs: List[float] = []

        for train_idx, val_idx in cv.split(X, y, groups=groups):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

            if len(np.unique(y_val)) < 2 or len(np.unique(y_tr)) < 2:
                continue

            fold_model = calibrator.model.__class__(**calibrator.model.get_params())
            fold_model.fit(X_tr, y_tr)
            val_probs = fold_model.predict_proba(X_val)[:, 1]
            try:
                fold_auroc = compute_binary_metrics(y_val, val_probs)["auroc"]
                cv_aurocs.append(fold_auroc)
            except Exception:
                pass

        cv_auroc = float(np.mean(cv_aurocs)) if cv_aurocs else 0.5

        # Fit final model on all dev records
        calibrator.model.fit(X, y)
        calibrator.is_fitted = True

        # Always save to output directory
        out_cal_path = self.out_dir / "calibrator.joblib"
        calibrator.save(out_cal_path)

        chosen_method = "weighted_ensemble"
        if cv_auroc > ensemble_dev_auroc:
            chosen_method = "logistic_calibrator"
            print(f"[Calibrator Selection] CHOSEN: Logistic Calibrator (CV AUROC: {cv_auroc:.3f} > Ensemble: {ensemble_dev_auroc:.3f})")
        else:
            print(f"[Calibrator Selection] CHOSEN: Weighted Ensemble (Ensemble AUROC: {ensemble_dev_auroc:.3f} >= Calibrator CV: {cv_auroc:.3f})")

        return chosen_method, calibrator, cv_auroc

    def evaluate_methods(
        self,
        records: List[Dict[str, Any]],
        calibrator: LogisticCalibratorAggregator,
        chosen_method: str,
        chosen_detector_aggs: Dict[str, str],
        chosen_ensemble_agg: str,
    ) -> Dict[str, Any]:
        """Compute metrics on held-out test split, excluding failures and evaluating common subset."""
        active_detectors = [
            d for d in ["nli", "llm_judge", "self_consistency"]
            if getattr(getattr(self.config.detectors, d, None), "enabled", True)
        ]
        only_nli = (active_detectors == ["nli"])

        dev_records = [r for r in records if r["split"] == "dev"]
        test_records = [r for r in records if r["split"] == "test"]

        # Unified scoring with score_record
        for r in records:
            scores, feats = score_record(r, detector_aggs=chosen_detector_aggs, ensemble_agg=chosen_ensemble_agg)
            r["detector_scores"] = scores
            if only_nli:
                r["detector_scores"]["NLI-only"] = scores.get("nli")
            elif calibrator.is_fitted:
                r["detector_scores"]["logistic_calibrator"] = float(calibrator.model.predict_proba(feats.reshape(1, -1))[0, 1])
            else:
                r["detector_scores"]["logistic_calibrator"] = scores.get("weighted_ensemble", 0.5)

        if only_nli:
            method_names = ["NLI-only"]
            chosen_method = "NLI-only"
        else:
            method_names = list(active_detectors)
            if len(active_detectors) >= 2:
                method_names.append("weighted_ensemble")
                if calibrator.is_fitted or chosen_method == "logistic_calibrator":
                    method_names.append("logistic_calibrator")

        # Per-claim evidence stats across all records
        total_claims = 0
        no_evidence_claims = 0
        for r in records:
            rep = r.get("report")
            if not rep or not isinstance(rep, dict):
                continue
            for c in rep.get("claims", []):
                total_claims += 1
                ev = c.get("evidence", [])
                if not ev:
                    no_evidence_claims += 1
        no_ev_rate = (no_evidence_claims / total_claims) if total_claims > 0 else 0.0

        incomplete_count = sum(1 for r in records if is_record_incomplete(r))
        valid_test = [r for r in test_records if not is_record_incomplete(r)]
        total_failures = len(test_records) - len(valid_test)

        has_tokens = bool(self.counting_llm and self.counting_llm.has_tracked_tokens)
        total_prompt = self.counting_llm.total_prompt_tokens if (self.counting_llm and has_tokens) else None
        total_completion = self.counting_llm.total_completion_tokens if (self.counting_llm and has_tokens) else None
        total_tokens = (total_prompt + total_completion) if (has_tokens and total_prompt is not None and total_completion is not None) else None
        pricing_dict = getattr(self.config, "pricing", {})
        est_cost = (
            estimate_cost(
                self.provider_name,
                self.model_name,
                total_prompt or 0,
                total_completion or 0,
                pricing_dict,
            )
            if has_tokens
            else None
        )

        results: Dict[str, Any] = {
            "dataset": self.dataset,
            "provider": self.provider_name,
            "model": self.model_name,
            "chosen_aggregation": chosen_method,
            "chosen_detector_aggregations": chosen_detector_aggs,
            "chosen_ensemble_aggregation": chosen_ensemble_agg,
            "active_detectors": active_detectors,
            "claim_evidence_stats": {
                "total_claims": total_claims,
                "no_evidence_claims": no_evidence_claims,
                "no_evidence_rate": no_ev_rate,
            },
            "total_examples": len(records),
            "dev_count": len(dev_records),
            "test_count": len(test_records),
            "valid_test_count": len(valid_test),
            "failed_test_count": total_failures,
            "incomplete_examples_count": incomplete_count,
            "is_partial": self.is_partial,
            "max_llm_calls": self.max_llm_calls,
            "total_llm_calls_used": self.counting_llm.total_calls if self.counting_llm else 0,
            "token_usage": {
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "total_tokens": total_tokens,
                "estimated_cost_usd": est_cost if est_cost is not None else "unknown",
            },
            "class_balance": getattr(self, "class_balance", {}),
            "fingerprint": self.fingerprint,
            "methods": {},
            "common_subset": {},
        }

        # 1. Individual Method Evaluation on Valid Test Split
        for method in method_names:
            dev_scores = [
                r["detector_scores"].get(method)
                for r in dev_records
                if not is_record_incomplete(r) and r["detector_scores"].get(method) is not None
            ]
            dev_labels = [
                r["label"]
                for r in dev_records
                if not is_record_incomplete(r) and r["detector_scores"].get(method) is not None
            ]

            optimal_thresh = find_optimal_threshold(dev_labels, dev_scores, metric="f1")

            test_scores = []
            test_labels = []
            abstentions = 0

            for r in valid_test:
                score = r["detector_scores"].get(method)
                if score is None:
                    abstentions += 1
                else:
                    test_scores.append(score)
                    test_labels.append(r["label"])

            abstention_rate = abstentions / len(valid_test) if valid_test else 0.0

            if test_scores and len(np.unique(test_labels)) > 1:
                metrics = compute_binary_metrics(test_labels, test_scores, threshold=optimal_thresh)
                ci = compute_bootstrap_ci(test_labels, test_scores, threshold=optimal_thresh, seed=self.seed)
            elif test_scores and len(np.unique(test_labels)) == 1:
                metrics = compute_binary_metrics(test_labels, test_scores, threshold=optimal_thresh)
                ci = {"f1_ci": (metrics["f1"], metrics["f1"]), "auroc_ci": (0.5, 0.5)}
            else:
                # No predictions / all abstained / detector disabled -> show n/a
                metrics = {
                    "precision": 0.0,
                    "recall": 0.0,
                    "f1": 0.0,
                    "accuracy": 0.0,
                    "auroc": -1.0,
                    "auprc": 0.0,
                }
                ci = {"f1_ci": (0.0, 0.0), "auroc_ci": (-1.0, -1.0)}

            results["methods"][method] = {
                "threshold": optimal_thresh,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f1_ci": ci["f1_ci"],
                "accuracy": metrics["accuracy"],
                "auroc": metrics["auroc"],
                "auroc_ci": ci["auroc_ci"],
                "auprc": metrics["auprc"],
                "abstentions": abstentions,
                "abstention_rate": abstention_rate,
                "failures": total_failures,
            }

        # 2. Common Non-Abstaining Subset Evaluation
        if len(active_detectors) >= 2 and not only_nli:
            common_records = [
                r for r in valid_test
                if all(r["detector_scores"].get(m) is not None for m in method_names)
            ]
            results["common_subset_count"] = len(common_records)

            if common_records:
                common_labels = [r["label"] for r in common_records]
                for method in method_names:
                    scores = [r["detector_scores"][method] for r in common_records]
                    thresh = results["methods"][method]["threshold"]
                    metrics = compute_binary_metrics(common_labels, scores, threshold=thresh)
                    ci = compute_bootstrap_ci(common_labels, scores, threshold=thresh, seed=self.seed)
                    results["common_subset"][method] = {
                        "precision": metrics["precision"],
                        "recall": metrics["recall"],
                        "f1": metrics["f1"],
                        "f1_ci": ci["f1_ci"],
                        "accuracy": metrics["accuracy"],
                        "auroc": metrics["auroc"],
                        "auroc_ci": ci["auroc_ci"],
                        "auprc": metrics["auprc"],
                    }
        else:
            results["common_subset_count"] = 0
            results["common_subset"] = {}

        # 3. Sentence-Level Evaluation (WikiBio) using preserved sentence_spans
        has_sentence_annotations = any(r.get("claim_labels") is not None for r in valid_test)
        if has_sentence_annotations:
            results["sentence_level"] = self._compute_sentence_level_metrics(
                dev_records=[r for r in dev_records if not is_record_incomplete(r)],
                test_records=valid_test,
                chosen_detector_aggs=chosen_detector_aggs,
                active_detectors=active_detectors,
            )

        return results

    def _compute_sentence_level_metrics(
        self,
        dev_records: List[Dict[str, Any]],
        test_records: List[Dict[str, Any]],
        chosen_detector_aggs: Dict[str, str],
        active_detectors: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Sentence-level factual veracity metrics across detectors, excluding sentences with no overlapping claims."""
        if active_detectors is None:
            active_detectors = [
                d for d in ["nli", "llm_judge", "self_consistency"]
                if getattr(getattr(self.config.detectors, d, None), "enabled", True)
            ]
        only_nli = (active_detectors == ["nli"])
        if only_nli:
            methods = ["NLI-only"]
        else:
            methods = list(active_detectors)
            if len(active_detectors) >= 2:
                methods.append("weighted_ensemble")

        sentence_results: Dict[str, Any] = {
            "methods": {},
            "uncovered_sentences": 0,
            "evaluated_sentences": 0,
        }

        # Compute dev and test sentence scores per method
        dev_data: Dict[str, Tuple[List[int], List[float]]] = {m: ([], []) for m in methods}
        test_data: Dict[str, Tuple[List[int], List[float]]] = {m: ([], []) for m in methods}
        total_uncovered_test = 0
        total_eval_test = 0

        for r in dev_records:
            labels = r.get("claim_labels")
            spans = r.get("sentence_spans")
            rep = r.get("report")
            if not labels or not spans or not rep:
                continue
            claims = rep.get("claims", [])

            for m in methods:
                claim_spans_risks = []
                for c in claims:
                    span = (c.get("claim", {}).get("start_char", 0), c.get("claim", {}).get("end_char", 0))
                    if m == "weighted_ensemble":
                        risk = c.get("hallucination_score")
                        if risk is not None:
                            claim_spans_risks.append((span, float(risk)))
                    else:
                        det_key = "nli" if m == "NLI-only" else m
                        d_res = c.get("detector_results", {}).get(det_key)
                        if d_res:
                            v = d_res.get("verdict")
                            conf = d_res.get("confidence", 0.0)
                            err = d_res.get("error", False)
                            mapped = map_verdict_to_risk(v, conf, error=err)
                            if mapped is not None:
                                claim_spans_risks.append((span, float(mapped)))

                valid_sent_scores, _ = compute_sentence_scores(spans, claim_spans_risks)
                for s_idx, s_score in valid_sent_scores:
                    if s_idx < len(labels):
                        dev_data[m][0].append(labels[s_idx])
                        dev_data[m][1].append(s_score)

        primary_baseline = "NLI-only" if only_nli else ("weighted_ensemble" if "weighted_ensemble" in methods else (methods[0] if methods else ""))
        for r in test_records:
            labels = r.get("claim_labels")
            spans = r.get("sentence_spans")
            rep = r.get("report")
            if not labels or not spans or not rep:
                continue
            claims = rep.get("claims", [])

            for m in methods:
                claim_spans_risks = []
                for c in claims:
                    span = (c.get("claim", {}).get("start_char", 0), c.get("claim", {}).get("end_char", 0))
                    if m == "weighted_ensemble":
                        risk = c.get("hallucination_score")
                        if risk is not None:
                            claim_spans_risks.append((span, float(risk)))
                    else:
                        det_key = "nli" if m == "NLI-only" else m
                        d_res = c.get("detector_results", {}).get(det_key)
                        if d_res:
                            v = d_res.get("verdict")
                            conf = d_res.get("confidence", 0.0)
                            err = d_res.get("error", False)
                            mapped = map_verdict_to_risk(v, conf, error=err)
                            if mapped is not None:
                                claim_spans_risks.append((span, float(mapped)))

                valid_sent_scores, uncovered = compute_sentence_scores(spans, claim_spans_risks)
                if m == primary_baseline:
                    total_uncovered_test += uncovered
                    total_eval_test += len(valid_sent_scores)

                for s_idx, s_score in valid_sent_scores:
                    if s_idx < len(labels):
                        test_data[m][0].append(labels[s_idx])
                        test_data[m][1].append(s_score)

        sentence_results["uncovered_sentences"] = total_uncovered_test
        sentence_results["evaluated_sentences"] = total_eval_test

        for m in methods:
            dev_y, dev_scores = dev_data[m]
            test_y, test_scores = test_data[m]

            opt_thresh = find_optimal_threshold(dev_y, dev_scores, metric="f1") if dev_y else 0.5

            if test_y and len(np.unique(test_y)) > 0:
                metrics = compute_binary_metrics(test_y, test_scores, threshold=opt_thresh)
                ci = compute_bootstrap_ci(test_y, test_scores, threshold=opt_thresh, seed=self.seed)
            else:
                metrics = compute_binary_metrics([], [])
                ci = {"f1_ci": (0.0, 0.0), "auroc_ci": (0.5, 0.5)}

            sentence_results["methods"][m] = {
                "threshold": opt_thresh,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f1_ci": ci["f1_ci"],
                "accuracy": metrics["accuracy"],
                "auroc": metrics["auroc"],
                "auroc_ci": ci["auroc_ci"],
                "auprc": metrics["auprc"],
            }

        return sentence_results

    def generate_markdown_report(self, results: Dict[str, Any]) -> str:
        """Render results dictionary into a comprehensive Markdown table."""
        tokens_info = results.get("token_usage", {})
        tot_t = tokens_info.get("total_tokens")
        p_t = tokens_info.get("prompt_tokens")
        c_t = tokens_info.get("completion_tokens")
        cost_val = tokens_info.get("estimated_cost_usd")
        if isinstance(cost_val, (int, float)):
            cost_str = f"${cost_val:.4f}"
        else:
            cost_str = "unknown"

        if results.get("provider") == "none":
            prov_model_line = "- **Provider / Model**: `none` (NLI-only, no LLM)"
            token_str = "0 tokens (NLI-only, no LLM)"
            cost_str = "$0.0000"
        else:
            prov_model_line = f"- **Provider / Model**: `{results['provider']}` / `{results.get('model', 'default')}`"
            if tot_t is None:
                token_str = "unknown"
            else:
                sim_label = " simulated" if results.get("provider") == "mock" else ""
                token_str = f"{tot_t:,}{sim_label} tokens ({p_t:,} prompt, {c_t:,} completion)"

        ev_stats = results.get("claim_evidence_stats", {})
        tot_claims = ev_stats.get("total_claims", 0)
        no_ev_claims = ev_stats.get("no_evidence_claims", 0)
        no_ev_rate = ev_stats.get("no_evidence_rate", 0.0)

        lines = [
            f"# Evaluation Results: {results['dataset'].upper()}",
            prov_model_line,
            f"- **Data Source**: `{results.get('data_source', 'fixture').upper()}`",
            f"- **Chosen Method**: `{results['chosen_aggregation']}`",
            f"- **Samples**: {results['total_examples']} total ({results['dev_count']} dev / {results['test_count']} test)",
            f"- **Valid Test Evaluated**: {results.get('valid_test_count', 0)} (Failed: {results.get('failed_test_count', 0)})",
            f"- **Incomplete Examples (Excluded)**: {results.get('incomplete_examples_count', 0)}",
            f"- **Per-Claim No Evidence**: {no_ev_claims} / {tot_claims} ({no_ev_rate:.1%})",
            f"- **LLM Calls Used**: {results.get('total_llm_calls_used', 0)}",
            f"- **Token Usage**: {token_str} | Estimated Cost: {cost_str}",
        ]

        cb = results.get("class_balance", {})
        if cb:
            cb_str = f"{cb.get('positives', 0)} positive ({cb.get('positive_fraction', 0):.1%}) / {cb.get('negatives', 0)} negative ({cb.get('negative_fraction', 0):.1%})"
            lines.append(f"- **Response Class Balance**: {cb_str}")
            if cb.get("negative_fraction", 1.0) < 0.10:
                lines.extend([
                    "",
                    "> [!WARNING]",
                    f"> **SEVERE CLASS IMBALANCE**: Negatives comprise only {cb.get('negative_fraction', 0):.1%} of examples (< 10%).",
                ])

        if results.get("is_partial"):
            lines.extend([
                "",
                "> [!WARNING]",
                f"> **PARTIAL EVALUATION (Hard Budget Reached)**: Stopped after {results.get('total_llm_calls_used')} calls "
                f"(budget: {results.get('max_llm_calls')} calls).",
            ])

        active_detectors = results.get("active_detectors")
        if active_detectors is None and hasattr(self, "config") and hasattr(self.config, "detectors"):
            active_detectors = [
                d for d in ["nli", "llm_judge", "self_consistency"]
                if getattr(getattr(self.config.detectors, d, None), "enabled", True)
            ]
        only_nli = (
            results.get("chosen_aggregation") == "NLI-only"
            or (active_detectors is not None and active_detectors == ["nli"])
            or "NLI-only" in results.get("methods", {})
        )

        det_aggs = results.get("chosen_detector_aggregations", {})
        ens_agg = results.get("chosen_ensemble_aggregation", "mean")
        if det_aggs:
            agg_str = ", ".join(f"`{k}`: {v}" for k, v in det_aggs.items())
            lines.append(f"- **Detector Aggregations**: {agg_str}")
        if not only_nli and (active_detectors is None or len(active_detectors) >= 2):
            lines.append(f"- **Ensemble Alternative**: `{ens_agg}`")

        lines.extend([
            "",
            "## Response-Level Performance (Held-out Test Split)",
            "",
            "| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy | Abstentions | Failures |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        methods = results.get("methods", {})
        if only_nli:
            if "NLI-only" in methods:
                rendered_methods = {"NLI-only": methods["NLI-only"]}
            elif "nli" in methods:
                rendered_methods = {"NLI-only": methods["nli"]}
            else:
                rendered_methods = methods
        else:
            rendered_methods = {}
            for name, m in methods.items():
                if active_detectors is not None and name in ("nli", "llm_judge", "self_consistency") and name not in active_detectors:
                    continue
                rendered_methods[name] = m

        for name, m in rendered_methods.items():
            f1_str = format_metric(m["f1"], m["f1_ci"])
            auroc_str = format_metric(m["auroc"], m["auroc_ci"])
            agg_tag = f" ({det_aggs[name]})" if name in det_aggs else (f" ({ens_agg})" if name == "weighted_ensemble" else "")
            line = (
                f"| **{name}{agg_tag}** | {f1_str} | {auroc_str} | {m['auprc']:.3f} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['accuracy']:.3f} | "
                f"{m['abstentions']} ({m['abstention_rate']:.1%}) | {m['failures']} |"
            )
            lines.append(line)

        # Common Subset Section
        common = results.get("common_subset", {})
        if common and not only_nli and (active_detectors is None or len(active_detectors) >= 2):
            n_com = results.get("common_subset_count", 0)
            lines.extend([
                "",
                f"## Common Non-Abstaining Subset (N = {n_com})",
                "",
                "| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for name, m in common.items():
                if active_detectors is not None and name in ("nli", "llm_judge", "self_consistency") and name not in active_detectors:
                    continue
                f1_str = format_metric(m["f1"], m["f1_ci"])
                auroc_str = format_metric(m["auroc"], m["auroc_ci"])
                lines.append(
                    f"| **{name}** | {f1_str} | {auroc_str} | {m['auprc']:.3f} | "
                    f"{m['precision']:.3f} | {m['recall']:.3f} | {m['accuracy']:.3f} |"
                )

        if "sentence_level" in results and results["sentence_level"]:
            sl = results["sentence_level"]
            lines.extend([
                "",
                "## Sentence-Level Performance (WikiBio-GPT3)",
                f"- **Evaluated Sentences**: {sl.get('evaluated_sentences', 0)}",
                f"- **Uncovered Sentences Excluded**: {sl.get('uncovered_sentences', 0)}",
                "",
                "| Method | F1 (95% CI) | AUROC (95% CI) | AUPRC | Precision | Recall | Accuracy |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for m_name, sm in sl.get("methods", {}).items():
                if only_nli and m_name not in ("NLI-only", "nli"):
                    continue
                if not only_nli and active_detectors is not None and m_name in ("nli", "llm_judge", "self_consistency") and m_name not in active_detectors:
                    continue
                display_name = "NLI-only" if (only_nli and m_name == "nli") else m_name
                f1_str = format_metric(sm["f1"], sm["f1_ci"])
                auroc_str = format_metric(sm["auroc"], sm["auroc_ci"])
                lines.append(
                    f"| **{display_name}** | {f1_str} | {auroc_str} | {sm['auprc']:.3f} | "
                    f"{sm['precision']:.3f} | {sm['recall']:.3f} | {sm['accuracy']:.3f} |"
                )

        return "\n".join(lines) + "\n"

    def execute_dry_run(self) -> None:
        """Calculate and print resource estimates without making any API or model calls."""
        verbalize = getattr(self.config.eval, "verbalize_answers", True)
        examples, meta = load_benchmark(
            dataset_name=self.dataset,
            max_examples=self.max_examples,
            seed=self.seed,
            use_fixtures=self.use_fixtures,
            verbalize_answers=verbalize,
            return_metadata=True,
        )
        dev, test = split_dev_test(examples, dev_fraction=self.split_dev_fraction, seed=self.seed)
        n_total = len(examples)
        n_dev = len(dev)
        n_test = len(test)

        ce_calls = n_total if self.config.claim_extraction.method == "llm" else 0

        # Estimate claims per response by inspecting first 5 examples
        from src.claim_extraction.rule_extractor import split_into_sentences
        sample_5 = examples[:5]
        is_wikibio = "wikibio" in self.dataset.lower()

        if is_wikibio:
            sent_counts = [
                len(e.sentence_spans) if e.sentence_spans else len(split_into_sentences(e.response))
                for e in sample_5
            ]
            avg_claims = float(np.mean(sent_counts)) if sent_counts else 3.0
            est_claims_per_example = max(1.0, round(avg_claims, 1))
            assumption_msg = (
                f"Sampled from first {len(sample_5)} responses: sentence counts={sent_counts}, "
                f"mean={est_claims_per_example:.1f} claims/response (WikiBio sentence-level granularity)"
            )
        else:
            sent_counts = [
                len(split_into_sentences(e.response))
                for e in sample_5
            ]
            avg_claims = float(np.mean(sent_counts)) if sent_counts else 1.0
            est_claims_per_example = max(1.0, min(2.0, round(avg_claims, 1)))
            assumption_msg = (
                f"Sampled from first {len(sample_5)} responses: sentence counts={sent_counts}, "
                f"estimated={est_claims_per_example:.1f} claims/response (QA short answer expected 1-2 claims)"
            )

        judge_calls = round(n_total * est_claims_per_example) if self.config.detectors.llm_judge.enabled else 0

        # Cost accounting: OpenAI n=n is 1 API call; Anthropic & HF loop internally (n calls)
        if "anthropic" in self.provider_name.lower() or "hf" in self.provider_name.lower():
            sc_calls_per_sample = self.config.detectors.self_consistency.num_samples
        else:
            sc_calls_per_sample = 1

        if is_wikibio or not self.config.detectors.self_consistency.enabled:
            sc_calls = 0
        else:
            sc_calls = n_total * sc_calls_per_sample

        if self.provider_name == "none":
            ce_calls = 0
            judge_calls = 0
            sc_calls = 0
            total_calls = 0
            est_tokens = 0
        else:
            total_calls = ce_calls + judge_calls + sc_calls
            est_tokens = total_calls * 550

        print("=" * 60)
        print("[DRY RUN] HALLUCINATION DETECTION EVALUATION")
        print("=" * 60)
        print(f"Target Dataset:        {self.dataset} ({meta.get('data_source', 'unknown').upper()})")
        print(f"Requested Examples:    {self.max_examples}")
        print(f"Loaded Examples:       {n_total} ({n_dev} dev / {n_test} test)")
        positives = sum(1 for e in examples if e.label == 1)
        negatives = sum(1 for e in examples if e.label == 0)
        pos_frac = (positives / n_total) if n_total > 0 else 0.0
        neg_frac = (negatives / n_total) if n_total > 0 else 0.0
        print(f"Class Balance:         {positives} pos ({pos_frac:.1%}) / {negatives} neg ({neg_frac:.1%})")
        if neg_frac < 0.10:
            print(f"> [!WARNING] Class balance: negatives={negatives}/{n_total} ({neg_frac:.1%} < 10%)")
        print(f"LLM Provider:          {self.provider_name} (Model: {self.model_name})")
        print(f"Hard Call Budget:      {self.max_llm_calls or 'Unlimited'}")
        print("-" * 60)
        print("Detector Configuration:")
        print(f"  • NLI Cross-Encoder: {'ENABLED (Local CPU)' if self.config.detectors.nli.enabled else 'DISABLED'}")
        print(f"  • LLM-as-a-Judge:    {'ENABLED' if self.config.detectors.llm_judge.enabled else 'DISABLED'}")
        print(f"  • Self-Consistency:  {'ENABLED' if self.config.detectors.self_consistency.enabled else 'DISABLED'} "
              f"(Samples: {self.config.detectors.self_consistency.num_samples})")
        print("-" * 60)
        print("Estimated Resource Consumption:")
        print(f"  • Claim Extraction:    {ce_calls:4d} calls")
        print(f"  • Estimation Assumption: {assumption_msg}")
        print(f"  • LLM Judge:           {judge_calls:4d} calls (est. {est_claims_per_example:.1f} claims/resp)")
        print(f"  • Self-Consistency:    {sc_calls:4d} calls (accounting: {sc_calls_per_sample} call/example for {self.provider_name})")
        print("  ----------------------------------------")
        calls_label = f"{total_calls:4d} API calls (NLI-only, no LLM)" if self.provider_name == "none" else f"{total_calls:4d} API calls"
        print(f"  • Estimated LLM calls: {calls_label}")
        print(f"  • Estimated tokens:    ~{est_tokens:,} tokens")
        print("=" * 60)
        print("Dry-run complete. No LLM API calls or models were executed.")
        print("=" * 60)

    def execute(self) -> Dict[str, Any]:
        """Execute full evaluation workflow."""
        if self.dry_run:
            self.execute_dry_run()
            return {}

        # 1. Load benchmark examples
        verbalize = getattr(self.config.eval, "verbalize_answers", True)
        examples, meta = load_benchmark(
            dataset_name=self.dataset,
            max_examples=self.max_examples,
            seed=self.seed,
            use_fixtures=self.use_fixtures,
            verbalize_answers=verbalize,
            return_metadata=True,
        )

        positives = sum(1 for e in examples if e.label == 1)
        negatives = sum(1 for e in examples if e.label == 0)
        total_e = len(examples)
        pos_frac = (positives / total_e) if total_e > 0 else 0.0
        neg_frac = (negatives / total_e) if total_e > 0 else 0.0
        self.class_balance = {
            "total": total_e,
            "positives": positives,
            "negatives": negatives,
            "positive_fraction": round(pos_frac, 4),
            "negative_fraction": round(neg_frac, 4),
        }
        print(
            f"[Class Balance] Total: {total_e} | Positives (hallucinated): {positives} "
            f"({pos_frac:.1%}) | Negatives (factual): {negatives} ({neg_frac:.1%})"
        )
        if neg_frac < 0.10:
            warning_msg = (
                f"Class balance warning: Negative class (factual, label=0) is {negatives}/{total_e} "
                f"({neg_frac:.1%} < 10%). Severe class imbalance may distort precision and AUROC metrics."
            )
            logger.warning(warning_msg)
            print(f"> [!WARNING] {warning_msg}")

        # 2. Partition into dev and test splits strictly by group_id
        dev_examples, test_examples = split_dev_test(
            examples=examples,
            dev_fraction=self.split_dev_fraction,
            seed=self.seed,
        )

        # 3. Execute pipeline with caching and resume checks
        records = self.run_pipeline_on_dataset(dev_examples, test_examples)

        dev_records = [r for r in records if r["split"] == "dev"]

        # 4. Select best detector aggregation strategies on dev split only
        chosen_detector_aggs = self.select_detector_aggregations(dev_records)

        # 5. Select best ensemble aggregation strategy on dev split only
        chosen_ensemble_agg = self.select_ensemble_aggregation(dev_records, chosen_detector_aggs)

        # 6. Train & select calibrator on dev split only
        chosen_method, calibrator, _ = self.train_and_select_calibrator(dev_records, chosen_detector_aggs, chosen_ensemble_agg)

        # 7. Evaluate on test split
        results = self.evaluate_methods(
            records=records,
            calibrator=calibrator,
            chosen_method=chosen_method,
            chosen_detector_aggs=chosen_detector_aggs,
            chosen_ensemble_agg=chosen_ensemble_agg,
        )
        results["data_source"] = meta.get("data_source", "fixture")

        # 8. Save results.json and results.md
        with open(self.results_json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        md_content = self.generate_markdown_report(results)
        with open(self.results_md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        # 9. Run Error Analysis
        try:
            from evaluation.error_analysis import generate_error_analysis
            generate_error_analysis(
                outputs_path=self.outputs_path,
                out_path=self.out_dir / "error_analysis.md",
                method=chosen_method,
                threshold=results["methods"][chosen_method]["threshold"],
            )
        except Exception as e:
            logger.warning("Error analysis generation failed: %s", e)

        print("\n" + md_content)
        return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hallucination Detection Evaluation Runner")
    parser.add_argument(
        "--dataset",
        type=str,
        default="halueval_qa",
        choices=["halueval_qa", "wikibio_gpt3", "truthful_qa"],
        help="Benchmark dataset to evaluate.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=100,
        help="Maximum number of examples to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting and bootstrapping.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="mock",
        choices=["mock", "openai", "anthropic", "gemini", "hf_local", "none"],
        help="LLM provider for evaluation.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name override (takes precedence over environment variables and defaults).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to pipeline configuration YAML.",
    )
    parser.add_argument(
        "--split-dev-fraction",
        type=float,
        default=0.3,
        help="Fraction of examples reserved for dev split.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="evaluation_results",
        help="Directory to save outputs and results.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing outputs.jsonl cache.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Do not resume; recompute from scratch.",
    )
    parser.add_argument(
        "--use-fixtures",
        action="store_true",
        help="Force offline test fixtures instead of downloading from HuggingFace.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Calculate and print resource estimates without running any API calls or initializing providers.",
    )
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help="Hard budget for LLM API calls. Halts evaluation early when reached.",
    )
    parser.add_argument(
        "--no-self-consistency",
        action="store_true",
        help="Disable self-consistency detector during evaluation.",
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help="Disable LLM judge detector during evaluation.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        runner = EvaluationRunner(
            dataset=args.dataset,
            max_examples=args.max_examples,
            seed=args.seed,
            provider=args.provider,
            model=args.model,
            config_path=args.config,
            split_dev_fraction=args.split_dev_fraction,
            out_dir=args.out_dir,
            resume=args.resume,
            use_fixtures=args.use_fixtures,
            dry_run=args.dry_run,
            max_llm_calls=args.max_llm_calls,
            no_self_consistency=args.no_self_consistency,
            no_judge=args.no_judge,
        )
        runner.execute()
    except ProviderError as pe:
        logger.error("Provider error: %s", pe)
        print(f"Error: {pe}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as e:
        logger.error("Configuration / Evaluation error: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
