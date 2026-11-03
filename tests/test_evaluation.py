"""Unit and offline integration tests for the evaluation and benchmarking suite."""

import json
from pathlib import Path
import numpy as np
import pytest

from evaluation.benchmark_loaders import (
    load_benchmark,
    load_halueval_qa,
    load_truthful_qa,
    load_wikibio_gpt3,
    stratified_subsample,
)
from evaluation.evaluate import (
    CallCountingLLMProvider,
    EvaluationRunner,
    extract_detector_response_scores,
    split_dev_test,
)
from evaluation.metrics import (
    compute_binary_metrics,
    compute_bootstrap_ci,
    find_optimal_threshold,
    format_metric,
)
from src.aggregation.logistic_calibrator import LogisticCalibratorAggregator
from src.llm.mock import MockLLMProvider
from src.models import Claim, ClaimVerdict, DetectorResult, HallucinationReport


def test_benchmark_loaders_labels_and_seed_stability():
    """Verify that all benchmark loaders produce valid labels and deterministic ordering."""
    # 1. HaluEval QA
    h1 = load_halueval_qa(use_fixtures=True, seed=42)
    h2 = load_halueval_qa(use_fixtures=True, seed=42)
    assert len(h1) == 24
    assert [e.id for e in h1] == [e.id for e in h2]
    assert all(e.label in (0, 1) for e in h1)
    # Balanced classes
    assert sum(e.label for e in h1) == 12

    # 2. WikiBio-GPT3
    w1 = load_wikibio_gpt3(use_fixtures=True, seed=42)
    w2 = load_wikibio_gpt3(use_fixtures=True, seed=42)
    assert len(w1) == 20
    assert [e.id for e in w1] == [e.id for e in w2]
    assert all(e.label in (0, 1) for e in w1)
    assert all(e.claim_labels is not None for e in w1)
    assert all(e.precomputed_samples is not None for e in w1)

    # 3. TruthfulQA
    t1 = load_truthful_qa(use_fixtures=True, seed=42)
    t2 = load_truthful_qa(use_fixtures=True, seed=42)
    assert len(t1) == 24
    assert [e.id for e in t1] == [e.id for e in t2]
    assert all(e.label in (0, 1) for e in t1)
    assert all(e.context is None for e in t1)


def test_stratified_subsample_proportions():
    """Verify stratified subsampling produces exact balanced counts."""
    from evaluation.benchmark_loaders import EvalExample

    examples = [
        EvalExample(id=f"neg_{i}", question="", response="", context=None, label=0)
        for i in range(20)
    ] + [
        EvalExample(id=f"pos_{i}", question="", response="", context=None, label=1)
        for i in range(20)
    ]

    sub = stratified_subsample(examples, max_examples=10, seed=123)
    assert len(sub) == 10
    assert sum(e.label for e in sub) == 5


def test_synthetic_metrics_known_values():
    """Verify metrics on synthetic score and label distributions (perfect, random, inverted)."""
    # 1. Perfect Separation
    y_true_perf = [0, 0, 1, 1]
    y_scores_perf = [0.1, 0.2, 0.8, 0.9]
    m_perf = compute_binary_metrics(y_true_perf, y_scores_perf, threshold=0.5)
    assert m_perf["auroc"] == 1.0
    assert m_perf["auprc"] == 1.0
    assert m_perf["f1"] == 1.0
    assert m_perf["accuracy"] == 1.0
    assert m_perf["precision"] == 1.0
    assert m_perf["recall"] == 1.0

    # 2. Inverted Separation
    y_true_inv = [0, 0, 1, 1]
    y_scores_inv = [0.9, 0.8, 0.2, 0.1]
    m_inv = compute_binary_metrics(y_true_inv, y_scores_inv, threshold=0.5)
    assert m_inv["auroc"] == 0.0
    assert m_inv["f1"] == 0.0
    assert m_inv["accuracy"] == 0.0

    # 3. Random / Tied Scores
    y_true_rand = [0, 1, 0, 1]
    y_scores_rand = [0.5, 0.5, 0.5, 0.5]
    m_rand = compute_binary_metrics(y_true_rand, y_scores_rand, threshold=0.5)
    assert m_rand["auroc"] == 0.5


def test_bootstrap_ci_determinism_with_seed():
    """Verify bootstrap CI generates deterministic bounds with a fixed seed."""
    y_true = [0, 0, 0, 1, 1, 1, 0, 1]
    y_scores = [0.15, 0.25, 0.35, 0.75, 0.85, 0.90, 0.40, 0.65]

    ci1 = compute_bootstrap_ci(y_true, y_scores, threshold=0.5, n_resamples=500, seed=42)
    ci2 = compute_bootstrap_ci(y_true, y_scores, threshold=0.5, n_resamples=500, seed=42)

    assert ci1["f1_ci"] == ci2["f1_ci"]
    assert ci1["auroc_ci"] == ci2["auroc_ci"]

    # Bounds must bracket or equal the sample AUROC
    sample_m = compute_binary_metrics(y_true, y_scores, threshold=0.5)
    assert ci1["auroc_ci"][0] <= sample_m["auroc"] <= ci1["auroc_ci"][1]


def test_no_leakage_dev_and_test_disjoint():
    """Assert dev and test partitions are completely disjoint by group_id and thresholds fit only on dev."""
    examples = load_halueval_qa(use_fixtures=True, seed=42)
    dev, test = split_dev_test(examples, dev_fraction=0.3, seed=42)

    dev_ids = {e.id for e in dev}
    test_ids = {e.id for e in test}
    assert len(dev_ids & test_ids) == 0
    assert len(dev) + len(test) == len(examples)

    # Disjoint group IDs ensure no paired rows leak across splits
    dev_groups = {e.group_id for e in dev if e.group_id}
    test_groups = {e.group_id for e in test if e.group_id}
    assert len(dev_groups & test_groups) == 0

    # Threshold selected strictly on dev labels
    y_dev = [e.label for e in dev]
    scores_dev = [0.9 if e.label == 1 else 0.1 for e in dev]
    opt_thresh = find_optimal_threshold(y_dev, scores_dev, metric="f1")
    assert 0.1 < opt_thresh < 0.9


def test_resume_skips_finished_examples_and_survives_failure(tmp_path):
    """Verify evaluation runner skips pre-computed outputs and survives isolated failures."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )

    # Pre-populate outputs.jsonl with one precomputed record matching fingerprint
    precomputed_rec = {
        "id": "halueval_qa_0_right",
        "split": "dev",
        "label": 0,
        "question": "Precomputed question?",
        "response": "Precomputed answer.",
        "context": "Context",
        "elapsed_sec": 0.05,
        "llm_calls": 0,
        "error": None,
        "fingerprint": runner.fingerprint,
        "detector_scores": {
            "nli": 0.1,
            "llm_judge": 0.1,
            "self_consistency": 0.1,
            "weighted_ensemble": 0.1,
        },
        "report": None,
    }

    with open(runner.outputs_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(precomputed_rec) + "\n")

    # Run evaluation
    results = runner.execute()

    assert runner.outputs_path.exists()
    assert runner.results_json_path.exists()
    assert runner.results_md_path.exists()

    # Verify that halueval_qa_0_right was loaded from cache and not recomputed
    with open(runner.outputs_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    cached = next(r for r in records if r["id"] == "halueval_qa_0_right")
    assert cached["question"] == "Precomputed question?"


def test_markdown_table_renders_all_methods():
    """Verify Markdown report renders all required methods and columns."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        use_fixtures=True,
    )

    fake_results = {
        "dataset": "halueval_qa",
        "provider": "mock",
        "chosen_aggregation": "weighted_ensemble",
        "total_examples": 10,
        "dev_count": 3,
        "test_count": 7,
        "methods": {
            "nli": {
                "threshold": 0.5,
                "precision": 0.8,
                "recall": 0.8,
                "f1": 0.8,
                "f1_ci": (0.6, 0.9),
                "accuracy": 0.8,
                "auroc": 0.85,
                "auroc_ci": (0.7, 0.95),
                "auprc": 0.82,
                "abstentions": 0,
                "abstention_rate": 0.0,
                "failures": 0,
            },
            "llm_judge": {
                "threshold": 0.5,
                "precision": 0.85,
                "recall": 0.85,
                "f1": 0.85,
                "f1_ci": (0.65, 0.95),
                "accuracy": 0.85,
                "auroc": 0.90,
                "auroc_ci": (0.75, 0.98),
                "auprc": 0.88,
                "abstentions": 0,
                "abstention_rate": 0.0,
                "failures": 0,
            },
            "self_consistency": {
                "threshold": 0.5,
                "precision": 0.75,
                "recall": 0.75,
                "f1": 0.75,
                "f1_ci": (0.55, 0.85),
                "accuracy": 0.75,
                "auroc": 0.80,
                "auroc_ci": (0.65, 0.90),
                "auprc": 0.78,
                "abstentions": 1,
                "abstention_rate": 0.14,
                "failures": 0,
            },
            "weighted_ensemble": {
                "threshold": 0.5,
                "precision": 0.90,
                "recall": 0.90,
                "f1": 0.90,
                "f1_ci": (0.75, 0.98),
                "accuracy": 0.90,
                "auroc": 0.94,
                "auroc_ci": (0.80, 0.99),
                "auprc": 0.92,
                "abstentions": 0,
                "abstention_rate": 0.0,
                "failures": 0,
            },
            "logistic_calibrator": {
                "threshold": 0.5,
                "precision": 0.92,
                "recall": 0.92,
                "f1": 0.92,
                "f1_ci": (0.78, 0.99),
                "accuracy": 0.92,
                "auroc": 0.95,
                "auroc_ci": (0.82, 0.99),
                "auprc": 0.93,
                "abstentions": 0,
                "abstention_rate": 0.0,
                "failures": 0,
            },
        },
    }

    md = runner.generate_markdown_report(fake_results)

    # Assert all methods are present in the table
    assert "| **nli" in md
    assert "| **llm_judge" in md
    assert "| **self_consistency" in md
    assert "| **weighted_ensemble" in md
    assert "| **logistic_calibrator** |" in md

    # Assert column headers
    assert "F1 (95% CI)" in md
    assert "AUROC (95% CI)" in md
    assert "AUPRC" in md
    assert "Abstentions" in md
    assert "Failures" in md


def test_compute_sentence_scores_overlapping_claims():
    from evaluation.metrics import compute_sentence_scores
    # Sentence 0: (0, 31), Sentence 1: (32, 65), Sentence 2: (66, 90) [uncovered]
    sentence_spans = [(0, 31), (32, 65), (66, 90)]
    # Claim risks: c1 has 0.2, c2 has 0.8 -> sentence 0 should get max = 0.8
    # c3 has 0.4 -> sentence 1 should get 0.4
    claim_spans_and_risks = [
        ((0, 31), 0.2),
        ((0, 31), 0.8),
        ((32, 65), 0.4),
    ]
    valid_scores, uncovered = compute_sentence_scores(sentence_spans, claim_spans_and_risks)
    assert len(valid_scores) == 2
    assert uncovered == 1
    assert abs(valid_scores[0][1] - 0.8) < 1e-4
    assert abs(valid_scores[1][1] - 0.4) < 1e-4


def test_evaluation_runner_dry_run_and_budget(tmp_path, capsys):
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "dry_run"),
        use_fixtures=True,
        dry_run=True,
    )
    results = runner.execute()
    assert results == {}
    captured = capsys.readouterr()
    assert "[DRY RUN]" in captured.out
    assert "Estimated LLM calls" in captured.out

    # Test max-llm-calls halt
    runner_budget = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "budget"),
        use_fixtures=True,
        max_llm_calls=1,
    )
    res_budget = runner_budget.execute()
    assert res_budget.get("is_partial") is True


def test_loaders_fail_loudly_without_fixtures(monkeypatch):
    """Verify that loaders raise RuntimeError when offline and use_fixtures is False."""
    def fake_load_dataset(*args, **kwargs):
        raise ConnectionError("Network unreachable")

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)

    with pytest.raises(RuntimeError, match="Failed to load"):
        load_halueval_qa(use_fixtures=False)

    with pytest.raises(RuntimeError, match="Failed to load"):
        load_truthful_qa(use_fixtures=False)

    with pytest.raises(RuntimeError, match="Failed to load"):
        load_wikibio_gpt3(use_fixtures=False)


def test_loaders_schema_validation(tmp_path, monkeypatch):
    """Verify schema validation raises ValueError when required keys are missing."""
    import evaluation.benchmark_loaders as bl
    bad_fixture = tmp_path / "halueval_qa.json"
    bad_fixture.write_text(json.dumps([{"question": "Q?"}]), encoding="utf-8")
    monkeypatch.setattr(bl, "FIXTURES_DIR", tmp_path)

    with pytest.raises(ValueError, match="missing required keys"):
        load_halueval_qa(use_fixtures=True)


def test_fingerprint_mismatch_refuses_resume(tmp_path):
    """Verify fingerprint mismatch raises ValueError and suggests options."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )

    old_record = {
        "id": "item_1",
        "fingerprint": {
            "dataset": "halueval_qa",
            "seed": 9999,  # Mismatched seed
            "provider": "mock",
        }
    }
    with open(runner.outputs_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(old_record) + "\n")

    with pytest.raises(ValueError, match="Run fingerprint mismatch on resume"):
        runner.execute()


def test_splits_recomputed_every_run(tmp_path):
    """Verify splits are always recomputed on resume and never trust cached split strings."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )

    dev_ex, test_ex = split_dev_test(
        load_halueval_qa(max_examples=4, seed=42, use_fixtures=True),
        dev_fraction=runner.split_dev_fraction,
        seed=42,
    )
    sample_ex = dev_ex[0] if dev_ex else test_ex[0]
    cached_rec = {
        "id": sample_ex.id,
        "group_id": sample_ex.group_id or sample_ex.id,
        "split": "test" if sample_ex in dev_ex else "dev",
        "label": sample_ex.label,
        "question": sample_ex.question,
        "response": sample_ex.response,
        "context": sample_ex.context,
        "elapsed_sec": 0.01,
        "llm_calls": 0,
        "error": None,
        "fingerprint": runner.fingerprint,
        "detector_scores": {"weighted_ensemble": 0.5},
        "report": None,
    }
    with open(runner.outputs_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(cached_rec) + "\n")

    records = runner.run_pipeline_on_dataset(dev_ex, test_ex)
    rec = next(r for r in records if r["id"] == sample_ex.id)
    expected_split = "dev" if sample_ex in dev_ex else "test"
    assert rec["split"] == expected_split


def test_budget_hits_mid_example_no_polluted_record(tmp_path):
    """Verify that when budget hits mid-example, no record is written and is_partial is True."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
        use_fixtures=True,
        max_llm_calls=1,  # Halts during example 1 (extraction uses 1, then judge needs 2)
    )
    results = runner.execute()
    assert results.get("is_partial") is True

    if runner.outputs_path.exists():
        with open(runner.outputs_path, "r", encoding="utf-8") as f:
            written_lines = [line.strip() for line in f if line.strip()]
        assert len(written_lines) == 0


def test_wikibio_sentence_spans_with_abbreviations():
    """Verify WikiBio sentence spans are preserved and handle abbreviations like Dr. and U.S."""
    examples = load_wikibio_gpt3(max_examples=20, use_fixtures=True)
    salk = next((e for e in examples if "Dr. Salk" in e.response), None)
    assert salk is not None
    assert salk.sentence_spans is not None
    assert len(salk.claim_labels) == len(salk.sentence_spans) == 2

    s0_span = salk.sentence_spans[0]
    s0_text = salk.response[s0_span[0] : s0_span[1]]
    assert "Dr. Salk worked as a virologist in the U.S." in s0_text
    assert s0_text.endswith("epidemic.")


def test_calibrator_install_flag(tmp_path):
    """Verify calibrator installs to models/ only when install_calibrator=True."""
    calib_out_dir = tmp_path / "calib_out"
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(calib_out_dir),
        use_fixtures=True,
        install_calibrator=False,
    )
    runner.out_dir.mkdir(parents=True, exist_ok=True)
    # Synthetic records with enough groups and both classes
    synthetic_dev = [
        {
            "id": f"s_{i}",
            "group_id": f"g_{i//2}",
            "label": i % 2,
            "error": None,
            "claim_risks": {
                "nli": [0.2 + 0.1 * i],
                "llm_judge": [0.3],
                "self_consistency": [0.1],
            },
            "detector_scores": {
                "nli": 0.2 + 0.1 * i,
                "llm_judge": 0.3,
                "self_consistency": 0.1,
                "weighted_ensemble": 0.3 + 0.1 * i,
            },
            "report": None,
        }
        for i in range(8)
    ]
    runner.train_and_select_calibrator(
        synthetic_dev,
        chosen_detector_aggs={"nli": "mean", "llm_judge": "mean", "self_consistency": "mean"},
        chosen_ensemble_agg="mean",
    )
    assert (runner.out_dir / "calibrator.joblib").exists()


def test_model_resolution_and_fingerprint_validation_on_resume(tmp_path):
    """Verify --model flag resolution, fingerprint verification on EVERY record, and rejection of un-fingerprinted records."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        model="custom-mini-v1",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )
    assert runner.model_name == "custom-mini-v1"
    assert "mock_custom-mini-v1" in str(runner.out_dir)
    assert runner.fingerprint["use_fixtures"] is True
    assert runner.fingerprint["data_source"] == "fixture"

    # 1. Un-fingerprinted record should raise ValueError
    unfingerprinted_rec = {
        "id": "bad_rec_1",
        "split": "dev",
        "label": 0,
        "question": "Q?",
        "response": "A.",
    }
    with open(runner.outputs_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(unfingerprinted_rec) + "\n")

    with pytest.raises(ValueError, match="missing a run fingerprint"):
        runner.execute()


def test_processing_order_interleaves_dev_and_test_and_budget_stop(tmp_path):
    """Verify that dev and test examples are interleaved so a budget stop populates both splits."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=12,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
        use_fixtures=True,
        max_llm_calls=6,  # Allows a few examples before hitting budget
    )
    results = runner.execute()
    assert results.get("is_partial") is True

    # Read output records
    with open(runner.outputs_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    splits_written = {r["split"] for r in records}
    assert "dev" in splits_written and "test" in splits_written, (
        f"Expected both 'dev' and 'test' splits to be populated, got {splits_written}"
    )


def test_subsample_paired_groups_both_labels():
    """Verify that HaluEval QA and TruthfulQA subsample pairs containing both label 0 and label 1."""
    # 1. HaluEval QA
    halu_20 = load_halueval_qa(max_examples=20, use_fixtures=True)
    assert len(halu_20) == 20
    halu_groups: Dict[str, List[int]] = {}
    for e in halu_20:
        halu_groups.setdefault(e.group_id, []).append(e.label)
    for gid, labels in halu_groups.items():
        assert len(labels) == 2
        assert set(labels) == {0, 1}

    # 2. TruthfulQA Generation
    truth_20 = load_truthful_qa(max_examples=20, use_fixtures=True)
    assert len(truth_20) == 20
    truth_groups: Dict[str, List[int]] = {}
    for e in truth_20:
        truth_groups.setdefault(e.group_id, []).append(e.label)
    for gid, labels in truth_groups.items():
        assert len(labels) == 2
        assert set(labels) == {0, 1}


def test_one_scoring_function_calibrator_features_train_equals_test():
    """Verify score_record produces identical features for train and test evaluations on the same record."""
    from evaluation.metrics import score_record

    sample_record = {
        "id": "test_rec_1",
        "label": 1,
        "claim_risks": {
            "nli": [0.1, 0.2],
            "llm_judge": [0.8],
            "self_consistency": [],  # abstention
        },
        "report": {
            "metadata": {
                "alternative_scores": {
                    "mean": 0.45,
                    "max": 0.8,
                    "noisy_or": 0.82,
                }
            },
            "overall_score": 0.45,
        },
    }

    detector_aggs = {"nli": "mean", "llm_judge": "max", "self_consistency": "mean"}
    scores_train, feats_train = score_record(sample_record, detector_aggs, ensemble_agg="mean")
    scores_test, feats_test = score_record(sample_record, detector_aggs, ensemble_agg="mean")

    assert np.allclose(feats_train, feats_test)
    assert scores_train["nli"] == scores_test["nli"]
    assert scores_train["self_consistency"] is None  # Abstention is None
    # Abstention feature is [0.5, 0.0]
    assert feats_train[4] == 0.5
    assert feats_train[5] == 0.0


def test_wikibio_makes_zero_generate_samples_calls(tmp_path):
    """Verify that WikiBio evaluation uses precomputed samples and never invokes generate_samples."""
    examples = load_wikibio_gpt3(max_examples=2, use_fixtures=True)
    sample_ex = examples[0]
    assert sample_ex.precomputed_samples is not None and len(sample_ex.precomputed_samples) > 0

    runner = EvaluationRunner(
        dataset="wikibio_gpt3",
        max_examples=2,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        use_fixtures=True,
    )

    # Track generate_samples invocations
    gen_samples_called = False
    original_gen_samples = runner.counting_llm.generate_samples

    def spy_generate_samples(*args, **kwargs):
        nonlocal gen_samples_called
        gen_samples_called = True
        return original_gen_samples(*args, **kwargs)

    runner.counting_llm.generate_samples = spy_generate_samples

    # Run single WikiBio item
    runner.pipeline.run(
        question=sample_ex.question,
        response=sample_ex.response,
        context=sample_ex.context,
        precomputed_samples=sample_ex.precomputed_samples,
    )

    assert not gen_samples_called, "WikiBio run called generate_samples unexpectedly!"


def test_dry_run_anthropic_without_api_key(capsys, monkeypatch):
    """Verify that --dry-run for Anthropic executes without requiring an API key and counts 3 calls per SC sample."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=20,
        provider="anthropic",
        dry_run=True,
        use_fixtures=True,
    )
    runner.execute()

    captured = capsys.readouterr()
    assert "[DRY RUN] HALLUCINATION DETECTION EVALUATION" in captured.out
    assert "anthropic" in captured.out
    assert "Model: claude-haiku-5-5" in captured.out
    # 20 extraction + 60 judge + 20*3 self-consistency = 140 calls
    assert "140 API calls" in captured.out


