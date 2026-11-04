"""Inspection utility for hallucination evaluation outputs.

Usage:
  python -m evaluation.inspect_outputs [--outputs PATH] [--n 5] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional


def find_latest_outputs_file() -> Optional[Path]:
    """Find the most recently modified outputs.jsonl in evaluation_results."""
    candidates = list(Path("evaluation_results").glob("**/outputs.jsonl"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def inspect_records(outputs_path: Path, n: int = 5, seed: int = 42) -> int:
    """Print compact plain text summary of n randomly sampled evaluation outputs."""
    if not outputs_path.exists():
        print(f"Error: File not found: {outputs_path}", file=sys.stderr)
        return 1

    records: List[Dict[str, Any]] = []
    with open(outputs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        print(f"No records found in {outputs_path}", file=sys.stderr)
        return 0

    rng = random.Random(seed)
    sample_size = min(n, len(records))
    sampled = rng.sample(records, sample_size)

    sep_major = "=" * 80
    sep_minor = "-" * 80

    print(sep_major)
    print(f"INSPECTING {sample_size} RECORDS FROM: {outputs_path}")
    print(sep_major)

    for i, rec in enumerate(sampled, start=1):
        rec_id = rec.get("id", "unknown")
        split = rec.get("split", "unknown")
        label = rec.get("label", "?")
        label_str = "HALLUCINATED (1)" if label == 1 else "FACTUAL (0)"
        question = rec.get("question", "")
        response = rec.get("response", "")
        report = rec.get("report") or {}
        claims = report.get("claims", [])
        overall_score = report.get("overall_score", rec.get("detector_scores", {}).get("weighted_ensemble", 0.5))

        print(f"\n[{i}/{sample_size}] ID: {rec_id} | Split: {split} | Ground Truth: {label_str}")
        print(f"Q: {question}")
        print(f"A: {response}")
        print(f"Overall Hallucination Score: {overall_score:.3f}")
        print(sep_minor)

        if not claims:
            print("  (No atomic claims extracted)")
            continue

        for c_idx, c in enumerate(claims, start=1):
            claim_obj = c.get("claim", {})
            c_text = claim_obj.get("text", "")
            start = claim_obj.get("start_char", 0)
            end = claim_obj.get("end_char", 0)
            span_slice = response[start:end] if (0 <= start < end <= len(response)) else "<invalid span>"

            verdict = c.get("final_verdict", "Unknown")
            c_score = c.get("hallucination_score", 0.0)

            print(f"  Claim {c_idx}: \"{c_text}\"")
            print(f"    • Span [{start}:{end}]: \"{span_slice}\"")
            print(f"    • Verdict: {verdict} (Score: {c_score:.3f})")

            # Top evidence
            evidence_list = c.get("evidence", [])
            if evidence_list:
                top_ev = evidence_list[0]
                ev_text = top_ev.get("text", "").replace("\n", " ")
                if len(ev_text) > 120:
                    ev_text = ev_text[:117] + "..."
                ev_src = top_ev.get("source", "unknown")
                ev_score = top_ev.get("score", 0.0)
                print(f"    • Top Evidence ({ev_src}, score={ev_score:.2f}): \"{ev_text}\"")
            else:
                print("    • Top Evidence: (None retrieved)")

            # Detector results
            det_results = c.get("detector_results", {})
            for det_name, d_res in det_results.items():
                d_verdict = d_res.get("verdict", "Unknown")
                d_conf = d_res.get("confidence", 0.0)
                d_expl = d_res.get("explanation", "").replace("\n", " ")
                print(f"    • [{det_name}]: {d_verdict} (conf={d_conf:.2f}) - {d_expl}")

    print("\n" + sep_major)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect Hallucination Detection Outputs")
    parser.add_argument(
        "--outputs",
        type=str,
        default=None,
        help="Path to outputs.jsonl (defaults to most recently modified outputs file).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=5,
        help="Number of records to sample and inspect (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling records.",
    )

    args = parser.parse_args(argv)

    if args.outputs is not None:
        outputs_path = Path(args.outputs)
    else:
        found = find_latest_outputs_file()
        if found is None:
            print("Error: No outputs.jsonl found under evaluation_results/. Run evaluate.py first.", file=sys.stderr)
            return 1
        outputs_path = found

    return inspect_records(outputs_path=outputs_path, n=args.n, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
