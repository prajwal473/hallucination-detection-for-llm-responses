"""Evaluation metrics for Hallucination Detection: F1, AUROC, AUPRC, and Bootstrap CI."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def compute_binary_metrics(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute precision, recall, f1, accuracy, AUROC, and AUPRC for binary hallucination labels."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)

    if len(y_true_arr) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "accuracy": 0.0,
            "auroc": 0.5,
            "auprc": 0.0,
        }

    y_pred = (y_scores_arr >= threshold).astype(int)

    # Standard classification metrics
    precision = float(precision_score(y_true_arr, y_pred, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true_arr, y_pred))

    # AUROC and AUPRC require at least one sample from each class
    unique_classes = np.unique(y_true_arr)
    if len(unique_classes) > 1:
        try:
            auroc = float(roc_auc_score(y_true_arr, y_scores_arr))
        except Exception:
            auroc = 0.5
        try:
            auprc = float(average_precision_score(y_true_arr, y_scores_arr))
        except Exception:
            auprc = 0.0
    else:
        # Single class fallback
        auroc = 0.5
        auprc = float(np.mean(y_true_arr == 1))

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "auroc": auroc,
        "auprc": auprc,
    }


def find_optimal_threshold(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    metric: str = "f1",
    num_steps: int = 100,
) -> float:
    """Find the threshold in [0.05, 0.95] that maximizes the specified metric on the dev split."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)

    if len(y_true_arr) == 0 or len(np.unique(y_true_arr)) < 2:
        return 0.5

    best_thresh = 0.5
    best_score = -1.0

    threshold_candidates = np.linspace(0.05, 0.95, num_steps)
    if metric == "f1":
        # Fast vectorized pure NumPy F1 evaluation avoids 500+ scikit-learn validator roundtrips
        for thresh in threshold_candidates:
            y_pred = (y_scores_arr >= thresh)
            tp = int(np.sum(y_pred & (y_true_arr == 1)))
            fp = int(np.sum(y_pred & (y_true_arr == 0)))
            fn = int(np.sum((~y_pred) & (y_true_arr == 1)))
            denom = 2 * tp + fp + fn
            score = (2.0 * tp / denom) if denom > 0 else 0.0
            if score > best_score:
                best_score = score
                best_thresh = float(thresh)
    else:
        for thresh in threshold_candidates:
            metrics = compute_binary_metrics(y_true_arr, y_scores_arr, threshold=thresh)
            score = metrics.get(metric, 0.0)
            if score > best_score:
                best_score = score
                best_thresh = float(thresh)

    return best_thresh


def map_verdict_to_risk(verdict: Any, confidence: float = 0.0, error: bool = False) -> Optional[float]:
    """Single unified risk mapping function used across scoring and evaluation.

    Mapping:
      - error == True -> None
      - Supported -> 0.5 - 0.5 * confidence
      - Contradicted -> 0.5 + 0.5 * confidence
      - Unverifiable with confidence > 0 -> 0.5
      - Unverifiable with confidence == 0 (abstention) -> None
      - Other / unparseable -> None

    A weakly contradicted claim (e.g. confidence 0.1) scores 0.55 > 0.5.
    """
    if error:
        return None

    if hasattr(verdict, "value"):
        v_str = str(verdict.value).strip().lower()
    else:
        v_str = str(verdict).strip().lower()

    c = float(confidence)
    if "supp" in v_str:
        return float(0.5 - 0.5 * c)
    elif "contra" in v_str:
        return float(0.5 + 0.5 * c)
    elif "unverif" in v_str:
        if c > 0.0:
            return 0.5
        return None
    return None


def aggregate_claim_risks(
    risks: Sequence[float],
    method: str = "mean",
    default: float = 0.5,
) -> float:
    """Aggregate a sequence of claim-level risk scores into a single response score.

    Supported methods:
      - 'mean': Arithmetic average of valid claim risks.
      - 'max': Maximum claim risk across all extracted claims.
      - 'noisy_or': Probabilistic independent disjunction: 1 - prod(1 - r).

    Args:
        risks: List of claim-level risk floats in [0, 1].
        method: 'mean', 'max', or 'noisy_or'.
        default: Fallback score when risks list is empty (detector abstained).

    Returns:
        Aggregated response risk score in [0.0, 1.0].
    """
    valid = [float(r) for r in risks if r is not None and not np.isnan(r)]
    if not valid:
        return default

    clean_method = method.lower().strip()
    if clean_method == "max":
        return float(max(valid))
    if clean_method == "noisy_or":
        prod = 1.0
        for r in valid:
            prod *= (1.0 - min(max(r, 0.0), 1.0))
        return float(1.0 - prod)
    # Default: mean
    return float(np.mean(valid))


def score_record(
    record: Dict[str, Any],
    detector_aggs: Optional[Dict[str, str]] = None,
    ensemble_agg: str = "mean",
) -> Tuple[Dict[str, Optional[float]], np.ndarray]:
    """Single unified scoring function for an evaluation record.

    Computes:
      - per-detector score for 'nli', 'llm_judge', and 'self_consistency'
        from record['claim_risks'][det] using the detector's aggregation method.
        If a detector abstained (empty claim risks), its score is None.
      - ensemble score according to ensemble_agg ('mean', 'max', 'noisy_or') from
        record['report']['metadata']['alternative_scores'], falling back to
        record['detector_scores']['weighted_ensemble'] or 0.5.
      - calibrator feature vector (6-dim float32 array):
        [nli_score, nli_voted, judge_score, judge_voted, sc_score, sc_voted]
        where an abstained detector gets score 0.5 and voted 0.0.

    Returns:
        (scores_dict, calibrator_features_array)
    """
    detectors = ("nli", "llm_judge", "self_consistency")
    aggs = detector_aggs or {}
    claim_risks = record.get("claim_risks") or {}

    scores: Dict[str, Optional[float]] = {}
    feats: List[float] = []

    for d in detectors:
        risks = claim_risks.get(d, [])
        valid_risks = [float(r) for r in risks if r is not None and not np.isnan(r)]
        if valid_risks:
            method = aggs.get(d, "mean")
            s = aggregate_claim_risks(valid_risks, method=method)
            scores[d] = float(s)
            feats.extend([float(s), 1.0])
        else:
            scores[d] = None  # Abstention
            feats.extend([0.5, 0.0])

    # Ensemble score: pipeline's claim-level ensemble aggregated across claims
    rep = record.get("report")
    ens_score = None
    if rep and isinstance(rep, dict) and "claims" in rep:
        claims = rep.get("claims", [])
        claim_scores = [
            float(c["hallucination_score"])
            for c in claims
            if isinstance(c, dict) and c.get("hallucination_score") is not None
        ]
        if claim_scores:
            ens_score = aggregate_claim_risks(claim_scores, method=ensemble_agg)
        elif len(claims) == 0:
            ens_score = 0.0

    if ens_score is None:
        raw_ens = record.get("detector_scores", {}).get("weighted_ensemble")
        ens_score = float(raw_ens) if raw_ens is not None else None

    scores["weighted_ensemble"] = ens_score
    calibrator_features = np.array(feats, dtype=np.float32)

    return scores, calibrator_features


def compute_sentence_scores(
    sentence_spans: Sequence[Tuple[int, int]],
    claim_spans_and_risks: Sequence[Tuple[Tuple[int, int], float]],
) -> Tuple[List[Tuple[int, float]], int]:
    """Compute sentence-level hallucination risk scores from claim-level predictions.

    For WikiBio sentence-level evaluation, sentences with no overlapping claims are
    excluded from metric scoring and counted separately as uncovered.

    Args:
        sentence_spans: List of (start_char, end_char) boundaries for each sentence.
        claim_spans_and_risks: List of ((start_char, end_char), claim_risk) pairs.

    Returns:
        (valid_sentence_evaluations, uncovered_sentence_count)
        where each item in valid_sentence_evaluations is (sentence_index, max_claim_risk).
    """
    valid_scores: List[Tuple[int, float]] = []
    uncovered_count = 0

    for s_idx, (s_start, s_end) in enumerate(sentence_spans):
        overlapping_risks: List[float] = []
        for (c_start, c_end), risk in claim_spans_and_risks:
            # Overlap condition: max(c_start, s_start) < min(c_end, s_end)
            if max(c_start, s_start) < min(c_end, s_end):
                overlapping_risks.append(risk)

        if overlapping_risks:
            valid_scores.append((s_idx, float(max(overlapping_risks))))
        else:
            uncovered_count += 1

    return valid_scores, uncovered_count


def _fast_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fast F1 computation in pure NumPy."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float((2.0 * tp) / denom)


def _fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast AUROC calculation using Mann-Whitney U rank statistic with tie handling."""
    pos_mask = (y_true == 1)
    n_pos = int(np.sum(pos_mask))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=float)
    n = len(sorted_scores)

    i = 0
    while i < n:
        j = i
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        ranks[i:j] = avg_rank
        i = j

    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    u_stat = np.sum(orig_ranks[pos_mask]) - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_bootstrap_ci(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    threshold: float = 0.5,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% bootstrap confidence intervals for F1 and AUROC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_scores_arr = np.asarray(y_scores, dtype=float)
    n = len(y_true_arr)

    if n == 0:
        return {
            "f1_ci": (0.0, 0.0),
            "auroc_ci": (0.5, 0.5),
        }

    rng = np.random.RandomState(seed)
    f1_bootstraps: List[float] = []
    auroc_bootstraps: List[float] = []

    for _ in range(n_resamples):
        indices = rng.randint(0, n, size=n)
        sample_true = y_true_arr[indices]
        sample_scores = y_scores_arr[indices]

        # Fast F1
        sample_pred = (sample_scores >= threshold).astype(int)
        f1_bootstraps.append(_fast_f1(sample_true, sample_pred))

        # Fast AUROC
        auroc_bootstraps.append(_fast_auroc(sample_true, sample_scores))

    lower_p = (alpha / 2.0) * 100
    upper_p = (1.0 - alpha / 2.0) * 100

    f1_ci = (float(np.percentile(f1_bootstraps, lower_p)), float(np.percentile(f1_bootstraps, upper_p)))
    auroc_ci = (float(np.percentile(auroc_bootstraps, lower_p)), float(np.percentile(auroc_bootstraps, upper_p)))

    return {
        "f1_ci": f1_ci,
        "auroc_ci": auroc_ci,
    }


def format_metric(val: Optional[float], ci: Optional[Tuple[float, float]] = None) -> str:
    """Format metric value with optional bootstrap confidence interval."""
    if val is None or val < 0.0:
        return "n/a"
    if ci is None:
        return f"{val:.3f}"
    return f"{val:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
