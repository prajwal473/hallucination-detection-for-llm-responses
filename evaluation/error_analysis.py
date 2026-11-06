"""Error analysis for Hallucination Detection benchmark runs.

Reads cached outputs.jsonl and generates error_analysis.md detailing the top 10 false
positives and top 10 false negatives (by score margin), breakdown by error category,
and per-claim detector diagnostics.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def classify_error_category(record: Dict[str, Any]) -> str:
    """Categorize an error into one of the four benchmark error modes."""
    report = record.get("report")
    if not report:
        return "claim extraction span issue"

    claims = report.get("claims", [])
    if not claims:
        return "claim extraction span issue"

    # Category 1: Retrieval returned nothing
    all_empty_evidence = all(len(c.get("evidence", [])) == 0 for c in claims)
    if all_empty_evidence:
        return "retrieval returned nothing"

    # Category 2: Detector abstained or encountered error
    for c in claims:
        for det_res in c.get("detector_results", {}).values():
            if det_res.get("error") or (
                det_res.get("verdict") == "Unverifiable" and det_res.get("confidence", 0.0) == 0.0
            ):
                return "detector abstained"

    # Category 3: Detector disagreement
    for c in claims:
        verdicts = {
            det_res.get("verdict")
            for det_res in c.get("detector_results", {}).values()
            if not det_res.get("error")
        }
        if "Supported" in verdicts and "Contradicted" in verdicts:
            return "detector disagreement"

    # Category 4: Claim extraction / span alignment
    for c in claims:
        claim_data = c.get("claim", {})
        if claim_data.get("start_char", 0) == claim_data.get("end_char", 0):
            return "claim extraction span issue"

    return "detector disagreement"


def generate_error_analysis(
    outputs_path: Path | str,
    out_path: Path | str,
    method: str = "weighted_ensemble",
    threshold: float = 0.5,
) -> None:
    """Analyze evaluation records and generate error_analysis.md."""
    outputs_file = Path(outputs_path)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not outputs_file.exists():
        logger.warning("Outputs file '%s' does not exist; skipping error analysis.", outputs_file)
        return

    records: List[Dict[str, Any]] = []
    with open(outputs_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Focus on test split if present, otherwise all
    eval_pool = [r for r in records if r.get("split") == "test"]
    if not eval_pool:
        eval_pool = records

    false_positives: List[Tuple[float, Dict[str, Any]]] = []
    false_negatives: List[Tuple[float, Dict[str, Any]]] = []
    error_counts: Dict[str, int] = {
        "retrieval returned nothing": 0,
        "detector abstained": 0,
        "detector disagreement": 0,
        "claim extraction span issue": 0,
    }

    for r in eval_pool:
        label = r.get("label", 0)
        score = r.get("detector_scores", {}).get(method)
        if score is None and method == "NLI-only":
            score = r.get("detector_scores", {}).get("nli")
        if score is None:
            score = 0.5

        pred = 1 if score >= threshold else 0

        if pred != label:
            cat = classify_error_category(r)
            error_counts[cat] = error_counts.get(cat, 0) + 1

            if pred == 1 and label == 0:
                # False positive: ground truth is factual, model flagged as hallucination
                margin = score - threshold
                false_positives.append((margin, r))
            elif pred == 0 and label == 1:
                # False negative: ground truth is hallucinated, model passed as factual
                margin = threshold - score
                false_negatives.append((margin, r))

    # Sort descending by margin
    if threshold is None or not isinstance(threshold, (int, float)):
        threshold = 0.5
    else:
        threshold = float(threshold)

    false_positives.sort(key=lambda x: x[0], reverse=True)
    false_negatives.sort(key=lambda x: x[0], reverse=True)

    top_fp = false_positives[:10]
    top_fn = false_negatives[:10]

    lines = [
        "# Error Analysis Report",
        f"- **Method Analyzed**: `{method}` (Decision Threshold: `{threshold:.3f}`)",
        f"- **Total Evaluated**: {len(eval_pool)}",
        f"- **Total False Positives**: {len(false_positives)}",
        f"- **Total False Negatives**: {len(false_negatives)}",
        "",
        "## Error Category Breakdown",
        "",
        "| Error Category | Count | Description |",
        "| :--- | :---: | :--- |",
        f"| **Retrieval returned nothing** | {error_counts['retrieval returned nothing']} | No context or web evidence was retrieved for the claims. |",
        f"| **Detector abstained** | {error_counts['detector abstained']} | At least one detector abstained or failed with an error. |",
        f"| **Detector disagreement** | {error_counts['detector disagreement']} | Active detectors reached conflicting verdicts on claims. |",
        f"| **Claim extraction span issue** | {error_counts['claim extraction span issue']} | Missing, empty, or misaligned claim character spans. |",
        "",
        "---",
        "",
        "## Top 10 False Positives (Factual Answers Flagged as Hallucination)",
        "",
    ]

    if not top_fp:
        lines.append("_No false positives recorded in this evaluation run._\n")
    else:
        for idx, (margin, r) in enumerate(top_fp, 1):
            score = r.get("detector_scores", {}).get(method)
            if score is None and method == "NLI-only":
                score = r.get("detector_scores", {}).get("nli")
            if score is None:
                score = 0.5
            lines.append(f"### FP #{idx}: Example `{r.get('id')}` (Score: {score:.3f}, Margin: +{margin:.3f})")
            lines.append(f"- **Question**: {r.get('question')}")
            lines.append(f"- **Response**: {r.get('response')}")
            lines.append(f"- **Reference Context**: {r.get('context') or '*(None - Web Retrieval)*'}")

            report = r.get("report") or {}
            claims = report.get("claims", [])
            lines.append("- **Claim Diagnostics**:")
            for c_idx, c in enumerate(claims, 1):
                claim_text = c.get("claim", {}).get("text", "")
                final_v = c.get("final_verdict", "")
                c_score = c.get("hallucination_score", 0.0)
                lines.append(f"  - **Claim {c_idx}**: \"{claim_text}\" -> `{final_v}` (Score: {c_score:.2f})")

                # Retrieved Evidence
                evs = c.get("evidence", [])
                if evs:
                    top_ev = evs[0]
                    raw_ev = top_ev.get("text", "").replace("\n", " ")
                    is_trunc = len(raw_ev) > 160
                    ev_text = raw_ev[:160] + ("..." if is_trunc else "")
                    lines.append(f"    - *Top Evidence* (`{top_ev.get('source')}`): \"{ev_text}\"")
                else:
                    lines.append("    - *Top Evidence*: None retrieved")

                # Detector Breakdown
                det_strs = []
                for det_name, det_res in c.get("detector_results", {}).items():
                    det_strs.append(
                        f"`{det_name}`: {det_res.get('verdict')} (conf={det_res.get('confidence', 0.0):.2f})"
                    )
                lines.append(f"    - *Detectors*: {' | '.join(det_strs)}")
            lines.append("")

    lines.extend([
        "---",
        "",
        "## Top 10 False Negatives (Hallucinations Missed / Deemed Factual)",
        "",
    ])

    if not top_fn:
        lines.append("_No false negatives recorded in this evaluation run._\n")
    else:
        for idx, (margin, r) in enumerate(top_fn, 1):
            score = r.get("detector_scores", {}).get(method)
            if score is None and method == "NLI-only":
                score = r.get("detector_scores", {}).get("nli")
            if score is None:
                score = 0.5
            lines.append(f"### FN #{idx}: Example `{r.get('id')}` (Score: {score:.3f}, Margin: +{margin:.3f})")
            lines.append(f"- **Question**: {r.get('question')}")
            lines.append(f"- **Response**: {r.get('response')}")
            lines.append(f"- **Reference Context**: {r.get('context') or '*(None - Web Retrieval)*'}")

            report = r.get("report") or {}
            claims = report.get("claims", [])
            lines.append("- **Claim Diagnostics**:")
            for c_idx, c in enumerate(claims, 1):
                claim_text = c.get("claim", {}).get("text", "")
                final_v = c.get("final_verdict", "")
                c_score = c.get("hallucination_score", 0.0)
                lines.append(f"  - **Claim {c_idx}**: \"{claim_text}\" -> `{final_v}` (Score: {c_score:.2f})")

                # Retrieved Evidence
                evs = c.get("evidence", [])
                if evs:
                    top_ev = evs[0]
                    raw_ev = top_ev.get("text", "").replace("\n", " ")
                    is_trunc = len(raw_ev) > 160
                    ev_text = raw_ev[:160] + ("..." if is_trunc else "")
                    lines.append(f"    - *Top Evidence* (`{top_ev.get('source')}`): \"{ev_text}\"")
                else:
                    lines.append("    - *Top Evidence*: None retrieved")

                # Detector Breakdown
                det_strs = []
                for det_name, det_res in c.get("detector_results", {}).items():
                    det_strs.append(
                        f"`{det_name}`: {det_res.get('verdict')} (conf={det_res.get('confidence', 0.0):.2f})"
                    )
                lines.append(f"    - *Detectors*: {' | '.join(det_strs)}")
            lines.append("")

    with open(out_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    logger.info("Error analysis saved to %s", out_file)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate error analysis for evaluation outputs")
    parser.add_argument("--outputs", type=str, required=True, help="Path to outputs.jsonl")
    parser.add_argument("--out", type=str, default="error_analysis.md", help="Destination path")
    parser.add_argument("--method", type=str, default="weighted_ensemble", help="Method name")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold")
    args = parser.parse_args(argv)

    generate_error_analysis(
        outputs_path=args.outputs,
        out_path=args.out,
        method=args.method,
        threshold=args.threshold,
    )
    return 0


if __name__ == "__main__":
    main()
