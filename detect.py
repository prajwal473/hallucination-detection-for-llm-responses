#!/usr/bin/env python3
"""Command-line interface for the Hallucination Detection system."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from rich.console import Console
    from src.models import HallucinationReport

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def build_parser() -> argparse.ArgumentParser:
    """Build and configure the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="detect",
        description="Hallucination Detection for LLM Responses - Verification & Claim Attribution CLI",
    )

    parser.add_argument(
        "-q", "--question",
        type=str,
        required=True,
        help="The original user question or prompt.",
    )

    response_group = parser.add_mutually_exclusive_group(required=True)
    response_group.add_argument(
        "-r", "--response",
        type=str,
        help="LLM-generated response text to verify. Use '-' to read from standard input.",
    )
    response_group.add_argument(
        "--response-file",
        type=Path,
        help="Path to a text file containing the LLM-generated response.",
    )

    context_group = parser.add_mutually_exclusive_group()
    context_group.add_argument(
        "-c", "--context",
        type=str,
        default="",
        help="Optional reference source text / ground-truth context.",
    )
    context_group.add_argument(
        "--context-file",
        type=Path,
        help="Path to an optional text file containing reference context.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to custom YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["mock", "openai", "anthropic", "gemini", "hf_local", "none"],
        default=None,
        help="Override the LLM provider (default: from config / DEFAULT_LLM_PROVIDER).",
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Disable automatic Wikipedia/web search fallback when context is absent.",
    )
    parser.add_argument(
        "--no-self-consistency",
        action="store_true",
        help="Disable the SelfCheckGPT self-consistency detector.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw machine-readable JSON matching HallucinationReport schema.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Display verbose execution timings and component status.",
    )

    return parser


def read_input_texts(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve and read response and context texts from CLI arguments."""
    # 1. Read Response Text
    if args.response == "-":
        response_text = sys.stdin.read()
    elif args.response is not None:
        response_text = args.response
    elif args.response_file is not None:
        if not args.response_file.exists():
            raise FileNotFoundError(f"Response file not found: {args.response_file}")
        response_text = args.response_file.read_text(encoding="utf-8")
    else:
        raise ValueError("Either --response or --response-file must be specified.")

    # 2. Read Context Text
    if args.context_file is not None:
        if not args.context_file.exists():
            raise FileNotFoundError(f"Context file not found: {args.context_file}")
        context_text = args.context_file.read_text(encoding="utf-8")
    else:
        context_text = args.context or ""

    return response_text, context_text


def print_cli_report(
    report: HallucinationReport,
    is_mock: bool,
    console: Console,
    verbose: bool = False,
) -> None:
    """Render a human-friendly formatted terminal report with Rich."""
    from rich import box
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from src.models import ClaimVerdict
    from src.rendering import render_segments

    # 1. Mock Warning Banner
    if is_mock:
        console.print(
            Panel(
                "[bold yellow]⚠️  [WARNING] MOCK PROVIDER ACTIVE: results are simulated and not meaningful.[/bold yellow]\n"
                "[dim]Set DEFAULT_LLM_PROVIDER and an API key (e.g. OPENAI_API_KEY) in .env for real factual verification.[/dim]",
                title="[bold yellow]Mock Mode[/bold yellow]",
                border_style="yellow",
            )
        )

    # 2. Score Summary
    score = report.overall_score
    if score >= 0.65:
        score_color = "red"
        status_label = "HIGH RISK (Likely Hallucinated)"
    elif score <= 0.35:
        score_color = "green"
        status_label = "LOW RISK (Factual / Supported)"
    else:
        score_color = "yellow"
        status_label = "MEDIUM RISK (Unverifiable or Mixed)"

    console.print()
    score_text = Text()
    score_text.append("Overall Hallucination Score: ", style="bold")
    score_text.append(f"{score:.2f} / 1.00  ", style=f"bold {score_color}")
    score_text.append(f"[{status_label}]", style=f"bold {score_color}")
    console.print(Panel(score_text, title="Evaluation Summary", border_style=score_color))

    # 3. Claims Verification Table
    if report.claims:
        table = Table(
            title="Claim-Level Verification Breakdown",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("ID", justify="center", style="cyan", width=6)
        table.add_column("Claim Text", style="white")
        table.add_column("Verdict", justify="center", width=14)
        table.add_column("Score", justify="right", width=8)
        table.add_column("Detector Breakdown", style="dim")

        for cv in report.claims:
            v = cv.final_verdict
            if v == ClaimVerdict.SUPPORTED:
                v_style = "[bold green]Supported[/bold green]"
            elif v == ClaimVerdict.CONTRADICTED:
                v_style = "[bold red]Contradicted[/bold red]"
            else:
                v_style = "[bold yellow]Unverifiable[/bold yellow]"

            # Format detector breakdown
            breakdown_parts = []
            for det_name, det_res in cv.detector_results.items():
                short_name = {"nli": "NLI", "llm_judge": "Judge", "self_consistency": "Consist"}.get(det_name, det_name)
                breakdown_parts.append(f"{short_name}:{det_res.verdict.value[:4]}({det_res.confidence:.2f})")
            breakdown_str = " | ".join(breakdown_parts) if breakdown_parts else "N/A"

            table.add_row(
                cv.claim.claim_id,
                cv.claim.text,
                v_style,
                f"{cv.hallucination_score:.2f}",
                breakdown_str,
            )
        console.print(table)
    else:
        console.print("[dim italic]No atomic claims were extracted from the response.[/dim italic]")

    # 4. Color-Rendered Highlighted Response Text
    console.print("\n[bold cyan]Attributed Response Text Spans:[/bold cyan]")
    legend_text = Text()
    legend_text.append("Legend: ", style="dim")
    legend_text.append(" Supported ", style="bold black on green")
    legend_text.append(" ")
    legend_text.append(" Unverifiable ", style="bold black on yellow")
    legend_text.append(" ")
    legend_text.append(" Hallucinated ", style="bold white on red")
    console.print(legend_text)
    console.print()

    rendered_text = Text()
    segments = render_segments(
        report.response,
        report.hallucinated_spans,
        report.supported_spans,
        report.unverifiable_spans,
    )
    for seg_text, seg_label in segments:
        if seg_label == "hallucinated":
            rendered_text.append(seg_text, style="bold white on red")
        elif seg_label == "unverifiable":
            rendered_text.append(seg_text, style="bold black on yellow")
        elif seg_label == "supported":
            rendered_text.append(seg_text, style="bold black on green")
        else:
            rendered_text.append(seg_text)

    console.print(Panel(rendered_text, title="Span Attribution", box=box.ROUNDED))

    # 5. Metadata Warnings
    warnings = report.metadata.get("warnings", [])
    if warnings:
        console.print("\n[bold yellow]Warnings:[/bold yellow]")
        for w in warnings:
            console.print(f"  • [yellow]{w}[/yellow]")

    # 6. Verbose Diagnostics
    if verbose:
        console.print("\n[bold blue]Diagnostics & Timing:[/bold blue]")
        elapsed = report.metadata.get("elapsed_times", {})
        for stage, duration in elapsed.items():
            console.print(f"  • {stage}: {duration * 1000:.1f}ms")
        alt = report.metadata.get("alternative_scores", {})
        console.print(f"  • Alternative scores: {alt}")


def main(argv: Optional[List[str]] = None) -> int:
    """Execute the detection CLI command."""
    parser = build_parser()

    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2

    from rich.console import Console
    from src.config import load_config
    from src.detectors.factory import build_detectors
    from src.llm.factory import get_llm_provider
    from src.pipeline import HallucinationDetector

    # Initialize Consoles
    console = Console()
    err_console = Console(stderr=True)

    # Read Inputs
    try:
        response_text, context_text = read_input_texts(args)
    except FileNotFoundError as e:
        err_console.print(f"[bold red]Argument Error:[/bold red] {e}")
        return 2
    except Exception as e:
        err_console.print(f"[bold red]Argument Error:[/bold red] {e}")
        return 2

    # Load Configuration & Overrides
    try:
        config = load_config(args.config)
        if args.provider:
            config.default_llm_provider = args.provider
        if config.default_llm_provider == "none":
            config.claim_extraction.method = "rule"
            config.detectors.llm_judge.enabled = False
            config.detectors.self_consistency.enabled = False
            config.retrieval.backend = "numpy"
        if args.no_web:
            config.retrieval.allow_web_fallback = False
        if args.no_self_consistency:
            config.detectors.self_consistency.enabled = False

        target_provider = config.default_llm_provider
        allow_mock = (target_provider == "mock")
        rpm = getattr(config.llm, "max_requests_per_minute", None)
        try:
            llm_provider = get_llm_provider(
                target_provider,
                allow_mock_fallback=allow_mock,
                max_requests_per_minute=rpm,
            )
        except (ValueError, Exception) as pe:
            from src.llm.base import ProviderError
            if isinstance(pe, (ValueError, ProviderError)):
                err_console.print(f"[bold red]Provider Configuration Error:[/bold red] {pe}")
                print(f"Error: {pe}", file=sys.stderr)
                return 2
            raise

        is_mock = getattr(llm_provider, "__class__", type(llm_provider)).__name__ == "MockLLMProvider"

        from evaluation.offline import default_offline_nli_predict
        nli_predict_fn = default_offline_nli_predict if is_mock else None
        detectors = build_detectors(config, llm_provider, nli_predict_fn=nli_predict_fn)
        pipeline = HallucinationDetector(config=config, llm_provider=llm_provider, detectors=detectors)

        report = pipeline.run(question=args.question, response=response_text, context=context_text)

    except BaseException as e:
        from src.llm.base import ProviderError
        if isinstance(e, ProviderError):
            err_console.print(f"[bold red]Provider Error:[/bold red] {e}")
            print(f"Error: {e}", file=sys.stderr)
            return 2
        if args.verbose:
            import traceback
            traceback.print_exc()
        else:
            err_console.print(f"[bold red]Pipeline Error:[/bold red] {e}")
        return 1

    # Output formatting
    if args.json:
        if is_mock:
            print(
                "[WARNING] MOCK PROVIDER: results are not meaningful, set DEFAULT_LLM_PROVIDER and an API key",
                file=sys.stderr,
            )
        print(report.model_dump_json(indent=2))
    else:
        print_cli_report(report, is_mock=is_mock, console=console, verbose=args.verbose)

    return 0


if __name__ == "__main__":
    sys.exit(main())
