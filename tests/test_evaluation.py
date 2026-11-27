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


def test_markdown_table_renders_all_methods(tmp_path):
    """Verify Markdown report renders all required methods and columns."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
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

    assert runner.outputs_path.exists()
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


def test_calibrator_saved_to_out_dir(tmp_path):
    """Verify calibrator is always saved to out_dir/calibrator.joblib."""
    calib_out_dir = tmp_path / "calib_out"
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(calib_out_dir),
        use_fixtures=True,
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
        max_llm_calls=20,  # Allows >= 6 examples to complete before budget stop
    )
    results = runner.execute()
    assert results.get("is_partial") is True

    # Read output records
    with open(runner.outputs_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert len(records) >= 6, f"Expected at least 6 completed examples, got {len(records)}"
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


def test_dry_run_anthropic_without_api_key(capsys, monkeypatch, tmp_path):
    """Verify that --dry-run for Anthropic executes without requiring an API key and counts 3 calls per SC sample."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=20,
        provider="anthropic",
        out_dir=str(tmp_path / "dry_run_anthropic"),
        dry_run=True,
        use_fixtures=True,
    )
    runner.execute()

    captured = capsys.readouterr()
    assert "[DRY RUN] HALLUCINATION DETECTION EVALUATION" in captured.out
    assert "anthropic" in captured.out
    assert "Model: claude-haiku-5-5" in captured.out
    assert "Estimation Assumption: Sampled from first 5 responses" in captured.out
    # 20 extraction + 20 judge (sampled 1.0 claims/resp) + 20*3 self-consistency = 100 calls
    assert "100 API calls" in captured.out


def test_verbalize_qa_deterministic_template_and_subject_retention():
    """Verify deterministic template '{question without ?}: {answer}.' and subject retention."""
    from evaluation.benchmark_loaders import verbalize_qa
    res = verbalize_qa("What is the capital of France?", "Paris")
    assert res == "What is the capital of France: Paris."

    # Test via loader
    examples = load_halueval_qa(use_fixtures=True, max_examples=2, verbalize_answers=True)
    ex = examples[0]
    assert ":" in ex.response
    # Question subject appears in the response
    q_words = [w for w in ex.question.rstrip("?").split() if len(w) > 4]
    if q_words:
        assert any(w.lower() in ex.response.lower() for w in q_words)


def test_call_budget_mid_example_with_claim_workers_writes_no_record(tmp_path):
    """Verify that hitting call budget mid-example with 4 claim workers writes zero in-progress records."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
        use_fixtures=True,
        max_llm_calls=1,  # Extraction takes 1 call; first claim worker triggers budget limit mid-example
    )
    results = runner.execute()
    assert results.get("is_partial") is True
    # The record that failed mid-example must NOT be written to outputs.jsonl
    with open(runner.outputs_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    assert len(records) == 0


def test_aggregation_selection_picks_max_on_synthetic_data(tmp_path):
    """Verify that select_detector_aggregations chooses 'max' when 'max' yields AUROC 1.0 vs 'mean' 0.0."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        use_fixtures=True,
    )
    # Synthetic records where 'max' gives perfect separation and 'mean' gives inverted separation
    dev_records = [
        # Example 0: label 0 (factual). Claims: [0.1, 0.9]. Under 'mean': 0.5. Under 'max': 0.9
        # Example 1: label 1 (hallucinated). Claims: [0.0, 0.95]. Under 'mean': 0.475. Under 'max': 0.95
        # Let's create clear separation:
        # label 0: claims [0.1, 0.1] -> mean 0.1, max 0.1
        # label 1: claims [0.0, 0.9] -> mean 0.45, max 0.9
        # To make 'max' strictly beat 'mean':
        # label 0: [0.2, 0.2] -> mean=0.2, max=0.2
        # label 0: [0.25, 0.25] -> mean=0.25, max=0.25
        # label 1: [0.0, 0.3] -> mean=0.15, max=0.3
        # label 1: [0.0, 0.35] -> mean=0.175, max=0.35
        # Under 'mean': labels [0, 0, 1, 1] have scores [0.2, 0.25, 0.15, 0.175] -> AUROC = 0.0 (inverted!)
        # Under 'max': labels [0, 0, 1, 1] have scores [0.2, 0.25, 0.3, 0.35] -> AUROC = 1.0 (perfect!)
        {"id": "r0", "label": 0, "error": None, "claim_risks": {"nli": [0.2, 0.2]}, "report": None},
        {"id": "r1", "label": 0, "error": None, "claim_risks": {"nli": [0.25, 0.25]}, "report": None},
        {"id": "r2", "label": 1, "error": None, "claim_risks": {"nli": [0.0, 0.3]}, "report": None},
        {"id": "r3", "label": 1, "error": None, "claim_risks": {"nli": [0.0, 0.35]}, "report": None},
    ]
    chosen = runner.select_detector_aggregations(dev_records)
    assert chosen["nli"] == "max"


def test_map_verdict_to_risk_all_branches():
    """Verify unified map_verdict_to_risk across all verdict, confidence, and error branches."""
    from evaluation.metrics import map_verdict_to_risk

    # 1. Error branch
    assert map_verdict_to_risk("Supported", 1.0, error=True) is None
    assert map_verdict_to_risk("Contradicted", 1.0, error=True) is None

    # 2. Supported branch: 0.5 - 0.5 * c
    assert map_verdict_to_risk("Supported", 1.0) == 0.0
    assert map_verdict_to_risk("Supported", 0.0) == 0.5
    assert pytest.approx(map_verdict_to_risk("Supported", 0.4), 0.001) == 0.30

    # 3. Contradicted branch: 0.5 + 0.5 * c
    assert map_verdict_to_risk("Contradicted", 1.0) == 1.0
    assert map_verdict_to_risk("Contradicted", 0.0) == 0.5
    # Weakly contradicted claim: c=0.1 -> 0.55 > 0.5
    weak_con = map_verdict_to_risk("Contradicted", 0.1)
    assert pytest.approx(weak_con, 0.001) == 0.55
    assert weak_con > 0.5

    # 4. Unverifiable with confidence > 0 -> 0.5
    assert map_verdict_to_risk("Unverifiable", 0.8) == 0.5
    assert map_verdict_to_risk("Unverifiable", 0.1) == 0.5

    # 5. Unverifiable with confidence == 0 (abstention) -> None
    assert map_verdict_to_risk("Unverifiable", 0.0) is None

    # 6. Unparseable / None
    assert map_verdict_to_risk(None, 0.0) is None
    assert map_verdict_to_risk("Unknown", 0.5) is None


def test_sentence_level_ensemble_scores_vary_and_inspect_outputs_prints_stored_score(tmp_path, capsys):
    """Verify that sentence-level scores vary across claims and inspect_outputs prints stored score."""
    from evaluation.metrics import compute_sentence_scores
    from evaluation.inspect_outputs import inspect_records

    sentence_spans = [(0, 20), (21, 45)]
    claim_spans_and_risks = [
        ((0, 10), 0.15),   # Claim 1 in Sentence 0 has low risk 0.15
        ((25, 40), 0.85),  # Claim 2 in Sentence 1 has high risk 0.85
    ]
    scores, uncovered = compute_sentence_scores(sentence_spans, claim_spans_and_risks)
    assert uncovered == 0
    assert len(scores) == 2
    # Sentence 0 score != Sentence 1 score
    assert scores[0][1] == 0.15
    assert scores[1][1] == 0.85
    assert scores[0][1] != scores[1][1]

    # Verify inspect_outputs prints the stored score
    outputs_file = tmp_path / "outputs.jsonl"
    record = {
        "id": "inspect_test_1",
        "split": "test",
        "label": 1,
        "question": "What is Python?",
        "response": "Python is a snake. Python is also a programming language.",
        "report": {
            "overall_score": 0.725,
            "claims": [
                {
                    "claim": {"text": "Python is a snake.", "start_char": 0, "end_char": 18},
                    "final_verdict": "Contradicted",
                    "hallucination_score": 0.725,
                    "evidence": [{"text": "Python is software.", "source": "wiki", "score": 0.9}],
                }
            ],
        },
    }
    with open(outputs_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    exit_code = inspect_records(outputs_file, n=1)
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Overall Hallucination Score: 0.725" in captured.out
    assert "Score: 0.725" in captured.out


def test_resume_refuses_when_any_of_ten_fingerprint_keys_change(tmp_path):
    """Verify that changing ANY of the 10 fingerprint keys refuses resume with a clear ValueError."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )
    base_fp = dict(runner.fingerprint)
    assert len(base_fp) == 10
    keys_to_test = list(base_fp.keys())

    for k in keys_to_test:
        mutated_fp = dict(base_fp)
        orig_val = mutated_fp[k]
        if isinstance(orig_val, bool):
            mutated_fp[k] = not orig_val
        elif isinstance(orig_val, int):
            mutated_fp[k] = orig_val + 999
        elif isinstance(orig_val, float):
            mutated_fp[k] = orig_val + 0.5
        else:
            mutated_fp[k] = f"{orig_val}_mutated"

        record = {
            "id": f"rec_{k}",
            "split": "dev",
            "label": 0,
            "question": "Q?",
            "response": "A.",
            "fingerprint": mutated_fp,
        }
        with open(runner.outputs_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        with pytest.raises(ValueError, match=f"Run fingerprint mismatch on resume.*{k}"):
            runner._load_cached_outputs()


def test_wikibio_find_sentence_char_spans_missing_sentence_raises_value_error():
    """Verify find_sentence_char_spans raises ValueError when a sentence cannot be found at cursor."""
    from evaluation.benchmark_loaders import find_sentence_char_spans
    text = "First sentence here. Second sentence follows."
    sentences = ["First sentence here.", "This sentence does not exist."]
    with pytest.raises(ValueError, match="could not be located in text at cursor position"):
        find_sentence_char_spans(text, sentences)


def test_wikibio_length_mismatch_raises_value_error(monkeypatch):
    """Verify load_wikibio_gpt3 raises ValueError if sentence count != annotation count."""
    fake_records = [
        {
            "wiki_bio_text": "Bio text.",
            "gpt3_sentences": ["Sent 1.", "Sent 2."],
            "annotation": ["accurate"],  # Only 1 annotation for 2 sentences!
        }
    ]
    monkeypatch.setattr("evaluation.benchmark_loaders.FIXTURES_DIR", Path("/fake"))
    from unittest.mock import patch, mock_open
    with patch("builtins.open", mock_open(read_data=json.dumps(fake_records))), \
         patch("pathlib.Path.exists", return_value=True):
        with pytest.raises(ValueError, match="does not match annotation count"):
            load_wikibio_gpt3(use_fixtures=True)


def test_resume_same_command_makes_zero_new_llm_calls_and_changing_seed_or_max_examples_refuses(tmp_path):
    """Verify resume: same command makes 0 new LLM calls; changing --seed or --max-examples refuses without overwriting."""
    runner1 = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )
    res1 = runner1.execute()
    calls1 = runner1.counting_llm.total_calls
    assert calls1 > 0
    assert runner1.outputs_path.exists()
    initial_content = runner1.outputs_path.read_text(encoding="utf-8")
    initial_lines = [l for l in initial_content.splitlines() if l.strip()]
    assert len(initial_lines) == 4

    # Run 2: Exact same command -> resumes from cache, makes 0 new LLM calls
    runner2 = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=True,
        use_fixtures=True,
    )
    res2 = runner2.execute()
    assert runner2.counting_llm.total_calls == 0
    assert runner2.outputs_path.read_text(encoding="utf-8") == initial_content

    # Run 3: Changed seed -> refuses with clear error, does not overwrite outputs.jsonl
    with pytest.raises(ValueError, match=r"(?s)Run fingerprint mismatch on resume.*seed"):
        EvaluationRunner(
            dataset="halueval_qa",
            max_examples=4,
            seed=999,
            provider="mock",
            out_dir=str(tmp_path),
            resume=True,
            use_fixtures=True,
        )
    assert runner2.outputs_path.read_text(encoding="utf-8") == initial_content

    # Run 4: Changed max_examples -> refuses with clear error, does not overwrite outputs.jsonl
    with pytest.raises(ValueError, match=r"(?s)Run fingerprint mismatch on resume.*max_examples"):
        EvaluationRunner(
            dataset="halueval_qa",
            max_examples=2,
            seed=42,
            provider="mock",
            out_dir=str(tmp_path),
            resume=True,
            use_fixtures=True,
        )
    assert runner2.outputs_path.read_text(encoding="utf-8") == initial_content


def test_wikibio_subject_extraction_deterministic_and_on_real_row():
    """Verify extract_wikibio_subject deterministically extracts name from wiki_bio_text, not response."""
    from evaluation.benchmark_loaders import extract_wikibio_subject

    # Real row 0 from potsawee/wiki_bio_gpt3_hallucination
    # Must be derived from wiki_real, NOT from the response
    wiki_real = "Sir John Russell Reynolds, 1st Baronet (22 May 1828 – 29 May 1896) was a British neurologist and physician."
    subj = extract_wikibio_subject(wiki_bio_text=wiki_real)
    assert subj == "Sir John Russell Reynolds, 1st Baronet"

    # Clause before comma
    wiki_comma = "Marie Curie, born Maria Sklodowska, was a pioneering physicist and chemist."
    assert extract_wikibio_subject(wiki_bio_text=wiki_comma) == "Marie Curie"

    # First words fallback (when neither " (" nor comma present, or long clause)
    # Must cap at a short noun phrase of at most 4 words
    wiki_fallback = "The famous French general Napoleon conquered extensive territories across Europe."
    extracted = extract_wikibio_subject(wiki_bio_text=wiki_fallback)
    assert extracted == "The famous French general"
    assert len(extracted.split()) <= 4


def test_pricing_table_and_unknown_cost(tmp_path):
    """Verify pricing table behavior: unknown cost when unconfigured, accurate USD when specified."""
    from evaluation.evaluate import estimate_cost

    # 1. Empty pricing table -> returns None (reported as 'unknown')
    assert estimate_cost("openai", "gpt-4o-mini", 1000, 500, {}) is None

    # 2. Configured pricing table -> returns calculated float
    pricing_cfg = {
        "gpt-4o-mini": {"input_per_million": 0.15, "output_per_million": 0.60},
        "claude-haiku-5-5": {"input_per_million": 0.25, "output_per_million": 1.25},
    }
    cost_oai = estimate_cost("openai", "gpt-4o-mini", 1_000_000, 1_000_000, pricing_cfg)
    assert cost_oai == 0.75

    cost_anth = estimate_cost("anthropic", "claude-haiku-5-5", 1_000_000, 1_000_000, pricing_cfg)
    assert cost_anth == 1.50

    # 3. Model not in table -> returns None
    assert estimate_cost("openai", "gpt-3.5-turbo", 1000, 500, pricing_cfg) is None

    # 4. In runner, default empty pricing leaves cost as 'unknown'
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "pricing_test"),
        resume=False,
        use_fixtures=True,
    )
    res = runner.execute()
    assert res["token_usage"]["estimated_cost_usd"] == "unknown"
    report_md = runner.generate_markdown_report(res)
    assert "Estimated Cost: unknown" in report_md
    assert "simulated tokens" in report_md


def test_sentence_level_abstained_claims_excluded(tmp_path):
    """Verify abstained claims are excluded from claim_spans_risks in sentence-level scoring."""
    runner = EvaluationRunner(
        dataset="wikibio_gpt3",
        max_examples=2,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "sent_abstain"),
        resume=False,
        use_fixtures=True,
    )
    # Synthetic record where claim 0 is abstained (Unverifiable with 0 confidence)
    record = {
        "claim_labels": [0, 1],
        "sentence_spans": [(0, 20), (21, 40)],
        "report": {
            "claims": [
                {
                    "claim": {"start_char": 0, "end_char": 20},
                    "detector_results": {
                        "nli": {"verdict": "Unverifiable", "confidence": 0.0, "error": False},
                        "llm_judge": {"verdict": "Supported", "confidence": 0.9, "error": False},
                    },
                    "hallucination_score": None,
                },
                {
                    "claim": {"start_char": 21, "end_char": 40},
                    "detector_results": {
                        "nli": {"verdict": "Contradicted", "confidence": 0.9, "error": False},
                        "llm_judge": {"verdict": "Contradicted", "confidence": 0.9, "error": False},
                    },
                    "hallucination_score": 0.9,
                },
            ]
        },
    }
    sl = runner._compute_sentence_level_metrics(
        dev_records=[record],
        test_records=[record],
        chosen_detector_aggs={"nli": "mean", "llm_judge": "mean"},
    )
    # Exact evaluated and uncovered counts: sentence 0 is uncovered because claim 0 was abstained
    assert sl["uncovered_sentences"] == 1
    assert sl["evaluated_sentences"] == 1

    # Assert that an abstained claim never contributes a 0.5 score
    from evaluation.metrics import compute_sentence_scores
    # When claim 0 is excluded due to abstention, claim_spans_and_risks contains only claim 1
    sent_spans = [(0, 20), (21, 40)]
    claim_spans_and_risks = [((21, 40), 0.9)]
    scores, uncovered_count = compute_sentence_scores(sent_spans, claim_spans_and_risks)
    assert uncovered_count == 1
    assert scores == [(1, 0.9)]
    # Sentence 0 is not scored and no evaluated score is 0.5
    assert not any(score == 0.5 for _, score in scores)


def test_class_balance_warning_and_storing(tmp_path, capsys):
    """Verify class balance is computed, stored in results, and warns when negatives < 10%."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "cb_test"),
        resume=False,
        use_fixtures=True,
    )
    res = runner.execute()
    assert "class_balance" in res
    cb = res["class_balance"]
    assert cb["total"] == 4
    assert cb["positives"] + cb["negatives"] == 4
    assert "positive_fraction" in cb
    assert "negative_fraction" in cb

    # Now verify warning when negatives < 10%
    runner.class_balance = {
        "total": 100,
        "positives": 95,
        "negatives": 5,
        "positive_fraction": 0.95,
        "negative_fraction": 0.05,
    }
    res["class_balance"] = runner.class_balance
    md = runner.generate_markdown_report(res)
    assert "SEVERE CLASS IMBALANCE" in md
    assert "5.0%" in md


def test_preexisting_evaluation_results_survives_pytest_run():
    """Prove that a pre-existing evaluation_results/ file survives a pytest run."""
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    eval_dir = repo_root / "evaluation_results"
    sentinel = eval_dir / "survival_test_sentinel.txt"

    created_eval_dir = not eval_dir.exists()
    eval_dir.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("sentinel data survives", encoding="utf-8")

    try:
        # Run a quick isolated pytest run via subprocess
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            str(repo_root / "tests" / "test_config.py"),
            "-q",
        ]
        res = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True)
        assert res.returncode == 0, f"Pytest subprocess failed: {res.stdout}\n{res.stderr}"

        # Assert sentinel file survived completely intact
        assert sentinel.exists(), "Pre-existing file in evaluation_results/ was unexpectedly deleted!"
        assert sentinel.read_text(encoding="utf-8") == "sentinel data survives"
    finally:
        if sentinel.exists():
            sentinel.unlink()
        if created_eval_dir and eval_dir.exists():
            try:
                eval_dir.rmdir()
            except OSError:
                pass


def test_evaluate_permanent_provider_error_exits_code_2(capsys, tmp_path):
    """Prove evaluate.py stops with exit code 2 and message on ProviderError without producing a report."""
    from unittest.mock import patch
    from evaluation.evaluate import main as eval_main
    from src.llm.base import ProviderError

    def fake_execute(*args, **kwargs):
        raise ProviderError("OpenAI quota exhausted: add credits at https://platform.openai.com/account/billing")

    with patch("evaluation.evaluate.EvaluationRunner.execute", side_effect=fake_execute):
        code = eval_main([
            "--dataset", "halueval_qa",
            "--use-fixtures",
            "--provider", "mock",
            "--out-dir", str(tmp_path),
        ])

    assert code == 2
    captured = capsys.readouterr()
    assert "OpenAI quota exhausted: add credits at https://platform.openai.com/account/billing" in captured.err
    # Verify no report was produced
    assert not (tmp_path / "results.json").exists()
    assert not (tmp_path / "results.md").exists()


def test_evaluate_gemini_missing_api_key_or_model_exits_code_2(monkeypatch, capsys, tmp_path):
    """Verify evaluate.py stops with exit code 2 when gemini credentials or model are missing."""
    from evaluation.evaluate import main as eval_main

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    code = eval_main([
        "--dataset", "halueval_qa",
        "--use-fixtures",
        "--provider", "gemini",
        "--out-dir", str(tmp_path),
    ])
    assert code == 2
    captured = capsys.readouterr()
    assert "GEMINI_MODEL" in captured.err or "GEMINI_API_KEY" in captured.err


def test_incomplete_example_marked_and_rerun_on_resume(tmp_path):
    """Verify that failed work (extraction fallback or detector error) is marked 'incomplete',
    excluded from metrics, reported in results.md, and re-run on resume."""
    from src.pipeline import HallucinationDetector

    # Step 1: First run where detector errors on example 0
    original_run = HallucinationDetector.run
    call_idx = 0

    def patched_run(self, *args, **kwargs):
        nonlocal call_idx
        report = original_run(self, *args, **kwargs)
        if call_idx == 0:
            # Simulate a detector returning error=True on the first example
            for cv in report.claims:
                for d_name, d_res in list(cv.detector_results.items()):
                    cv.detector_results[d_name] = DetectorResult(
                        detector_name=d_name,
                        verdict=ClaimVerdict.UNVERIFIABLE,
                        confidence=0.0,
                        error=True,
                    )
                    break
        call_idx += 1
        return report

    eval_out = tmp_path / "eval_incomplete"
    from unittest.mock import patch
    with patch.object(HallucinationDetector, "run", patched_run):
        runner1 = EvaluationRunner(
            dataset="halueval_qa",
            max_examples=4,
            seed=42,
            provider="mock",
            out_dir=str(eval_out),
            resume=False,
            use_fixtures=True,
        )
        res1 = runner1.execute()

    # Verify first example was written with status: "incomplete"
    with open(runner1.outputs_path, "r", encoding="utf-8") as f:
        records1 = [json.loads(line) for line in f if line.strip()]

    assert records1[0]["status"] == "incomplete"
    assert all(r["status"] == "complete" for r in records1[1:])
    assert res1["incomplete_examples_count"] == 1

    # Verify results.md reports incomplete examples count
    md_text = runner1.results_md_path.read_text(encoding="utf-8")
    assert "- **Incomplete Examples (Excluded)**: 1" in md_text

    # Step 2: Resume run without errors. The incomplete record must NOT be treated as cached success; it must re-run!
    call_idx_resumed = 0

    def resumed_run(self, *args, **kwargs):
        nonlocal call_idx_resumed
        call_idx_resumed += 1
        return original_run(self, *args, **kwargs)

    with patch.object(HallucinationDetector, "run", resumed_run):
        runner2 = EvaluationRunner(
            dataset="halueval_qa",
            max_examples=4,
            seed=42,
            provider="mock",
            out_dir=str(eval_out),
            resume=True,
            use_fixtures=True,
        )
        res2 = runner2.execute()

    # Exactly 1 example was re-run (the incomplete one), while the 3 complete ones were cached!
    assert call_idx_resumed == 1
    assert res2["incomplete_examples_count"] == 0

    md_text_resumed = runner2.results_md_path.read_text(encoding="utf-8")
    assert "- **Incomplete Examples (Excluded)**: 0" in md_text_resumed


def test_no_self_consistency_and_no_judge_flags_and_na_dev_auroc(tmp_path, capsys):
    """Verify --no-self-consistency and --no-judge disable detectors and dev AUROC shows 'n/a'."""
    from evaluation.evaluate import build_parser

    # 1. Test CLI flags parse correctly
    parser = build_parser()
    args = parser.parse_args(["--no-self-consistency", "--no-judge"])
    assert args.no_self_consistency is True
    assert args.no_judge is True

    # 2. Test format_metric with negative value yields "n/a"
    assert format_metric(-1.0, (0.0, 1.0)) == "n/a"
    assert format_metric(None) == "n/a"

    # 3. Test EvaluationRunner with flags disabled
    eval_out = tmp_path / "eval_no_flags"
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(eval_out),
        resume=False,
        use_fixtures=True,
        no_self_consistency=True,
        no_judge=True,
    )
    assert runner.config.detectors.self_consistency.enabled is False
    assert runner.config.detectors.llm_judge.enabled is False

    runner.execute()
    captured = capsys.readouterr()
    # Check that for disabled detectors (e.g. self_consistency or llm_judge), CHOSEN prints (Dev AUROC: n/a)
    assert "Dev AUROC: n/a" in captured.out


def test_provider_none_evaluation_and_dry_run(tmp_path, capsys):
    """Verify --provider none enforces rule extraction, numpy backend, no LLM,
    shows 0 LLM calls in dry-run, and outputs 'NLI-only, no LLM' in results.md."""
    from evaluation.evaluate import EvaluationRunner, build_parser
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict

    # 1. Test CLI parsing includes 'none'
    parser = build_parser()
    args = parser.parse_args(["--provider", "none", "--dataset", "halueval_qa"])
    assert args.provider == "none"

    # 2. Dry-run test: shows 0 LLM calls and NLI-only note
    runner_dry = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="none",
        out_dir=str(tmp_path / "dry_out"),
        dry_run=True,
        use_fixtures=True,
    )
    res_dry = runner_dry.execute()
    assert res_dry == {}
    captured = capsys.readouterr()
    assert "Estimated LLM calls:    0 API calls (NLI-only, no LLM)" in captured.out
    assert "LLM Provider:          none (Model: none)" in captured.out

    # 3. Execution test with injected fake embedder + fake NLI for speed & socket isolation
    eval_dir = tmp_path / "eval_none"
    fake_embedder = DeterministicOfflineEmbedder()
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="none",
        out_dir=str(eval_dir),
        resume=False,
        use_fixtures=True,
        embedder=fake_embedder,
        nli_predict_fn=default_offline_nli_predict,
    )

    # Verify configuration: rule extraction, numpy backend, judge/self-consistency disabled
    assert runner.config.claim_extraction.method == "rule"
    assert runner.config.retrieval.backend == "numpy"
    assert runner.config.detectors.llm_judge.enabled is False
    assert runner.config.detectors.self_consistency.enabled is False
    assert runner.config.detectors.nli.enabled is True

    results = runner.execute()

    # Zero LLM calls made
    assert results["total_llm_calls_used"] == 0
    assert results["provider"] == "none"

    # results.md contains 'NLI-only, no LLM'
    md_content = runner.results_md_path.read_text(encoding="utf-8")
    assert "NLI-only, no LLM" in md_content
    assert "- **Provider / Model**: `none` (NLI-only, no LLM)" in md_content
    assert "0 tokens (NLI-only, no LLM)" in md_content
    assert "- **Per-Claim No Evidence**:" in md_content
    assert "| **NLI-only** |" in md_content
    assert "| **llm_judge" not in md_content
    assert "| **self_consistency" not in md_content
    assert "| **weighted_ensemble" not in md_content
    assert "| **logistic_calibrator" not in md_content
    assert "Common Non-Abstaining Subset" not in md_content


def test_markdown_report_per_claim_no_evidence_and_single_nli_only_row(tmp_path):
    """Verify results.md includes per-claim no evidence counts, prints a single NLI-only row
    when only NLI is active, and hides disabled detectors."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
        use_fixtures=True,
    )

    # 1. Test NLI-only report
    nli_only_results = {
        "dataset": "halueval_qa",
        "provider": "none",
        "chosen_aggregation": "NLI-only",
        "active_detectors": ["nli"],
        "total_examples": 10,
        "dev_count": 4,
        "test_count": 6,
        "claim_evidence_stats": {
            "total_claims": 12,
            "no_evidence_claims": 3,
            "no_evidence_rate": 0.25,
        },
        "methods": {
            "NLI-only": {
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
        },
    }
    md_nli = runner.generate_markdown_report(nli_only_results)
    assert "- **Per-Claim No Evidence**: 3 / 12 (25.0%)" in md_nli
    assert "- **Chosen Method**: `NLI-only`" in md_nli
    assert "| **NLI-only** |" in md_nli
    assert "| **nli" not in md_nli
    assert "| **llm_judge" not in md_nli
    assert "| **self_consistency" not in md_nli
    assert "| **weighted_ensemble" not in md_nli
    assert "| **logistic_calibrator" not in md_nli
    assert "Common Non-Abstaining Subset" not in md_nli

    # Count table rows in response level performance
    response_perf_section = md_nli.split("## Response-Level Performance")[1].split("##")[0] if "##" in md_nli.split("## Response-Level Performance")[1] else md_nli.split("## Response-Level Performance")[1]
    data_rows = [line for line in response_perf_section.strip().split("\n") if line.startswith("| **")]
    assert len(data_rows) == 1
    assert data_rows[0].startswith("| **NLI-only** |")

    # 2. Test hiding disabled detectors when self_consistency is disabled
    runner_no_sc = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path / "no_sc"),
        resume=False,
        use_fixtures=True,
        no_self_consistency=True,
    )
    partial_results = {
        "dataset": "halueval_qa",
        "provider": "mock",
        "chosen_aggregation": "weighted_ensemble",
        "active_detectors": ["nli", "llm_judge"],
        "total_examples": 10,
        "dev_count": 4,
        "test_count": 6,
        "claim_evidence_stats": {
            "total_claims": 8,
            "no_evidence_claims": 1,
            "no_evidence_rate": 0.125,
        },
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
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "f1_ci": (0.0, 0.0),
                "accuracy": 0.0,
                "auroc": -1.0,
                "auroc_ci": (-1.0, -1.0),
                "auprc": 0.0,
                "abstentions": 6,
                "abstention_rate": 1.0,
                "failures": 0,
            },
            "weighted_ensemble": {
                "threshold": 0.5,
                "precision": 0.9,
                "recall": 0.9,
                "f1": 0.9,
                "f1_ci": (0.7, 0.98),
                "accuracy": 0.9,
                "auroc": 0.92,
                "auroc_ci": (0.78, 0.98),
                "auprc": 0.91,
                "abstentions": 0,
                "abstention_rate": 0.0,
                "failures": 0,
            },
        },
    }
    md_partial = runner_no_sc.generate_markdown_report(partial_results)
    assert "- **Per-Claim No Evidence**: 1 / 8 (12.5%)" in md_partial
    assert "| **nli" in md_partial
    assert "| **llm_judge" in md_partial
    assert "| **weighted_ensemble" in md_partial
    assert "| **self_consistency" not in md_partial


def test_skip_calibrator_selection_with_fewer_than_two_detectors(tmp_path):
    """Verify calibrator selection is skipped when fewer than 2 detectors are active."""
    runner = EvaluationRunner(
        dataset="halueval_qa",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        resume=False,
        use_fixtures=True,
        no_self_consistency=True,
        no_judge=True,
    )
    assert runner.config.detectors.nli.enabled is True
    assert runner.config.detectors.llm_judge.enabled is False
    assert runner.config.detectors.self_consistency.enabled is False

    chosen_method, calibrator, cv_auroc = runner.train_and_select_calibrator(
        dev_records=[],
        chosen_detector_aggs={"nli": "mean"},
        chosen_ensemble_agg="mean",
    )
    assert chosen_method == "NLI-only"
    assert calibrator.is_fitted is False
    assert cv_auroc == 0.5


def test_context_provided_zero_evidence_marked_incomplete_and_excluded_from_metrics(tmp_path):
    """Verify that any example where context was provided but every claim got zero evidence
    is marked 'incomplete', excluded from metrics, reported in results.md, and re-run on resume."""
    from evaluation.evaluate import is_record_incomplete
    from src.pipeline import HallucinationDetector

    # 1. Unit test is_record_incomplete
    rec_with_ctx_zero_ev = {
        "context": "Marie Curie was a physicist and chemist.",
        "status": "complete",
        "error": None,
        "report": {
            "claims": [
                {"claim": {"text": "She won a Nobel Prize."}, "evidence": []},
                {"claim": {"text": "She lived in Paris."}, "evidence": []},
            ],
            "metadata": {"context_zero_evidence": True},
        },
    }
    assert is_record_incomplete(rec_with_ctx_zero_ev) is True

    rec_with_ctx_has_ev = {
        "context": "Marie Curie was a physicist and chemist.",
        "status": "complete",
        "error": None,
        "report": {
            "claims": [
                {"claim": {"text": "She won a Nobel Prize."}, "evidence": [{"text": "Nobel Prize in Physics", "source": "context"}]},
            ],
            "metadata": {"context_zero_evidence": False},
        },
    }
    assert is_record_incomplete(rec_with_ctx_has_ev) is False

    rec_no_ctx_zero_ev = {
        "context": "",
        "status": "complete",
        "error": None,
        "report": {
            "claims": [
                {"claim": {"text": "She won a Nobel Prize."}, "evidence": []},
            ],
            "metadata": {"context_zero_evidence": False},
        },
    }
    assert is_record_incomplete(rec_no_ctx_zero_ev) is False

    # 2. End-to-end test with EvaluationRunner on wikibio_gpt3
    original_run = HallucinationDetector.run
    call_idx = 0

    def patched_run(self, *args, **kwargs):
        nonlocal call_idx
        report = original_run(self, *args, **kwargs)
        if call_idx == 0:
            # Simulate retriever failure yielding zero evidence for all claims on example 0
            for cv in report.claims:
                cv.evidence = []
            if report.metadata:
                report.metadata["context_zero_evidence"] = True
        call_idx += 1
        return report

    eval_out = tmp_path / "eval_ctx_zero_ev"
    from unittest.mock import patch
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict

    with patch.object(HallucinationDetector, "run", patched_run):
        runner1 = EvaluationRunner(
            dataset="wikibio_gpt3",
            max_examples=4,
            seed=42,
            provider="mock",
            out_dir=str(eval_out),
            resume=False,
            use_fixtures=True,
            embedder=DeterministicOfflineEmbedder(),
            nli_predict_fn=default_offline_nli_predict,
        )
        res1 = runner1.execute()

    # Verify example 0 was written with status "incomplete"
    with open(runner1.outputs_path, "r", encoding="utf-8") as f:
        records1 = [json.loads(line) for line in f if line.strip()]

    incomplete_recs = [r for r in records1 if r["status"] == "incomplete"]
    assert len(incomplete_recs) >= 1
    assert res1["incomplete_examples_count"] >= 1

    # Verify results.md reports incomplete examples count
    md_text = runner1.results_md_path.read_text(encoding="utf-8")
    assert f"- **Incomplete Examples (Excluded)**: {res1['incomplete_examples_count']}" in md_text

    # Verify resume re-runs incomplete examples
    runner2 = EvaluationRunner(
        dataset="wikibio_gpt3",
        max_examples=4,
        seed=42,
        provider="mock",
        out_dir=str(eval_out),
        resume=True,
        use_fixtures=True,
        embedder=DeterministicOfflineEmbedder(),
        nli_predict_fn=default_offline_nli_predict,
    )
    cached = runner2._load_cached_outputs()
    for inc_rec in incomplete_recs:
        assert inc_rec["id"] not in cached


def test_evaluation_runner_configures_nli_memory_constraints(tmp_path):
    """Verify runner sets batch_size=1, max_length=256, and max_evidence_chunks=1 for NLI."""
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict

    runner = EvaluationRunner(
        dataset="wikibio_gpt3",
        max_examples=2,
        seed=42,
        provider="mock",
        out_dir=str(tmp_path),
        use_fixtures=True,
        embedder=DeterministicOfflineEmbedder(),
        nli_predict_fn=default_offline_nli_predict,
    )
    assert runner.config.detectors.nli.batch_size == 1
    assert runner.config.detectors.nli.max_length == 256
    assert runner.config.detectors.nli.max_evidence_chunks == 1
    assert runner.detectors["nli"].batch_size == 1
    assert runner.detectors["nli"].max_length == 256
    assert runner.detectors["nli"].max_evidence_chunks == 1


def test_repeated_oom_stops_run_after_more_than_three_consecutive_examples(tmp_path):
    """Verify runner tolerates up to 3 consecutive OOMs, but stops on the 4th consecutive OOM."""
    from unittest.mock import patch
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict
    from src.pipeline import HallucinationDetector

    # Case A: exactly 3 consecutive OOMs followed by a success -> run completes without error
    call_idx_a = 0

    def patched_run_3_oom(self, *args, **kwargs):
        nonlocal call_idx_a
        call_idx_a += 1
        if call_idx_a <= 3:
            raise MemoryError("out of memory while allocating tensor")
        return HallucinationDetector.run(self, *args, **kwargs)

    out_a = tmp_path / "oom_3"
    with patch.object(HallucinationDetector, "run", patched_run_3_oom):
        runner_a = EvaluationRunner(
            dataset="wikibio_gpt3",
            max_examples=4,
            seed=42,
            provider="mock",
            out_dir=str(out_a),
            use_fixtures=True,
            embedder=DeterministicOfflineEmbedder(),
            nli_predict_fn=default_offline_nli_predict,
        )
        res_a = runner_a.execute()
        assert res_a is not None

    # Case B: 4 consecutive OOMs (> 3 in a row) -> raises exact message
    call_idx_b = 0

    def patched_run_4_oom(self, *args, **kwargs):
        nonlocal call_idx_b
        call_idx_b += 1
        raise MemoryError("paging file is too small")

    out_b = tmp_path / "oom_4"
    with patch.object(HallucinationDetector, "run", patched_run_4_oom):
        runner_b = EvaluationRunner(
            dataset="wikibio_gpt3",
            max_examples=4,
            seed=42,
            provider="mock",
            out_dir=str(out_b),
            use_fixtures=True,
            embedder=DeterministicOfflineEmbedder(),
            nli_predict_fn=default_offline_nli_predict,
        )
        with pytest.raises(RuntimeError, match="repeated memory failure: free RAM or increase the paging file"):
            runner_b.execute()


def test_record_with_detector_error_marked_incomplete(tmp_path):
    """Verify any record with a detector error is marked status 'incomplete'."""
    from unittest.mock import patch
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict
    from src.pipeline import HallucinationDetector

    original_run = HallucinationDetector.run
    call_idx = 0

    def patched_run(self, *args, **kwargs):
        nonlocal call_idx
        report = original_run(self, *args, **kwargs)
        if call_idx == 0:
            for cv in report.claims:
                if "nli" in cv.detector_results:
                    cv.detector_results["nli"].error = True
                    cv.detector_results["nli"].explanation = "Detector error: simulated crash"
        call_idx += 1
        return report

    out_dir = tmp_path / "det_err"
    with patch.object(HallucinationDetector, "run", patched_run):
        runner = EvaluationRunner(
            dataset="wikibio_gpt3",
            max_examples=2,
            seed=42,
            provider="mock",
            out_dir=str(out_dir),
            use_fixtures=True,
            embedder=DeterministicOfflineEmbedder(),
            nli_predict_fn=default_offline_nli_predict,
        )
        res = runner.execute()

    with open(runner.outputs_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    assert records[0]["status"] == "incomplete"
    assert res["incomplete_examples_count"] >= 1


def test_gc_collect_called_between_examples(tmp_path):
    """Verify gc.collect is invoked to free memory between examples."""
    from unittest.mock import patch
    import gc
    from evaluation.offline import DeterministicOfflineEmbedder, default_offline_nli_predict

    gc_calls = 0
    orig_collect = gc.collect

    def counting_collect(*args, **kwargs):
        nonlocal gc_calls
        gc_calls += 1
        return orig_collect(*args, **kwargs)

    with patch("gc.collect", side_effect=counting_collect):
        runner = EvaluationRunner(
            dataset="wikibio_gpt3",
            max_examples=2,
            seed=42,
            provider="mock",
            out_dir=str(tmp_path),
            use_fixtures=True,
            embedder=DeterministicOfflineEmbedder(),
            nli_predict_fn=default_offline_nli_predict,
        )
        runner.execute()

    # At least 2 calls (1 per example) plus runner cleanup
    assert gc_calls >= 2









