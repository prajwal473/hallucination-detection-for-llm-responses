"""Streamlit Web Application for interactive Hallucination Detection & Claim Attribution."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import streamlit as st

from src.config import AppConfig, load_config
from src.detectors.factory import build_detectors
from src.llm.factory import get_llm_provider
from src.models import ClaimVerdict, HallucinationReport
from src.pipeline import HallucinationDetector
from src.rendering import render_segments


# Page setup
st.set_page_config(
    page_title="Hallucination Detection for LLMs",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_sample_datasets() -> Dict[str, Dict[str, Any]]:
    """Load sample benchmark QA examples from data/samples directory."""
    samples: Dict[str, Dict[str, Any]] = {}
    samples_dir = Path("data/samples")
    if not samples_dir.exists():
        return samples

    for json_file in samples_dir.glob("*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                items = json.load(f)
                category = json_file.stem.replace("_sample", "").title()
                if isinstance(items, list):
                    for idx, item in enumerate(items, 1):
                        label = f"[{category}] #{idx}: {item.get('id', 'sample')}"
                        samples[label] = item
        except Exception:
            continue
    return samples


@st.cache_resource
def get_cached_pipeline(
    provider_name: str,
    enable_nli: bool,
    enable_judge: bool,
    enable_self_consistency: bool,
    allow_web_fallback: bool,
    supported_cutoff: float,
    contradicted_cutoff: float,
) -> HallucinationDetector:
    """Build and cache the HallucinationDetector pipeline based on configuration."""
    config = load_config()
    config.default_llm_provider = provider_name
    if provider_name == "none":
        config.claim_extraction.method = "rule"
        enable_judge = False
        enable_self_consistency = False
        config.retrieval.backend = "numpy"

    config.detectors.nli.enabled = enable_nli
    config.detectors.llm_judge.enabled = enable_judge
    config.detectors.self_consistency.enabled = enable_self_consistency
    config.retrieval.allow_web_fallback = allow_web_fallback
    config.aggregation.decision_thresholds.supported_cutoff = supported_cutoff
    config.aggregation.decision_thresholds.contradicted_cutoff = contradicted_cutoff

    allow_mock = (provider_name == "mock")
    rpm = getattr(config.llm, "max_requests_per_minute", None)
    llm_provider = get_llm_provider(
        provider_name,
        allow_mock_fallback=allow_mock,
        max_requests_per_minute=rpm,
    )
    from evaluation.offline import default_offline_nli_predict
    nli_fn = default_offline_nli_predict if allow_mock else None
    detectors = build_detectors(config, llm_provider, nli_predict_fn=nli_fn)
    return HallucinationDetector(config=config, llm_provider=llm_provider, detectors=detectors)


def escape_markdown_text(text: str) -> str:
    """Escape markdown syntax characters to prevent formatting disruption."""
    if not text:
        return ""
    chars_to_escape = ["*", "_", "`", "#", "|", "~"]
    res = text
    for ch in chars_to_escape:
        res = res.replace(ch, f"\\{ch}")
    return res


def build_highlighted_html(report: HallucinationReport) -> str:
    """Convert response text and resolved spans into safe, colored HTML markup."""
    segments = render_segments(
        report.response,
        report.hallucinated_spans,
        report.supported_spans,
        report.unverifiable_spans,
    )

    style_map = {
        "hallucinated": "background-color: #ffcdd2; color: #b71c1c; border-bottom: 2px solid #e53935; padding: 2px 4px; border-radius: 3px; font-weight: 500;",
        "unverifiable": "background-color: #fff9c4; color: #f57f17; border-bottom: 2px solid #fbc02d; padding: 2px 4px; border-radius: 3px;",
        "supported": "background-color: #c8e6c9; color: #1b5e20; border-bottom: 2px solid #43a047; padding: 2px 4px; border-radius: 3px;",
        "unlabeled": "",
    }

    html_parts: List[str] = []
    for text_seg, label in segments:
        safe_text = html.escape(text_seg).replace("\n", "<br>")
        style = style_map.get(label, "")
        if style:
            html_parts.append(f'<span style="{style}" title="{label.title()}">{safe_text}</span>')
        else:
            html_parts.append(safe_text)

    return (
        '<div style="font-family: inherit; font-size: 1.05rem; line-height: 1.8; '
        'background-color: #fafafa; padding: 1.25rem; border-radius: 8px; '
        'border: 1px solid #e0e0e0; color: #212121;">'
        + "".join(html_parts)
        + "</div>"
    )


def main():
    st.title("🔍 Hallucination Detection for LLM Responses")
    st.markdown(
        "Interactive claim attribution and verification system that decomposes LLM outputs into "
        "atomic claims, retrieves supporting evidence, and scores factual veracity."
    )

    # 1. Sidebar Controls
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Dynamically build provider options: default to "none", hide key-dependent providers unless env var is set
        available_providers = ["none"]
        if os.getenv("OPENAI_API_KEY"):
            available_providers.append("openai")
        if os.getenv("ANTHROPIC_API_KEY"):
            available_providers.append("anthropic")
        if os.getenv("GEMINI_API_KEY"):
            available_providers.append("gemini")
        available_providers.append("mock")
        if os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN"):
            available_providers.append("hf_local")

        provider_name = st.selectbox(
            "LLM Provider",
            options=available_providers,
            index=0,
            help="Select the LLM provider for claim extraction and verification judging.",
        )

        is_none_provider = (provider_name == "none")

        st.subheader("Active Detectors")
        enable_nli = st.checkbox(
            "NLI Cross-Encoder",
            value=True,
            help="DeBERTa-v3 cross-encoder entailment verification.",
        )
        enable_judge = st.checkbox(
            "LLM-as-a-Judge",
            value=False if is_none_provider else True,
            disabled=is_none_provider,
            help=(
                "Structured LLM evaluation of claim vs. evidence (disabled: requires an LLM provider with API key)."
                if is_none_provider
                else "Structured LLM evaluation of claim vs. evidence."
            ),
        )
        enable_self_consistency = st.checkbox(
            "Self-Consistency",
            value=False if is_none_provider else True,
            disabled=is_none_provider,
            help=(
                "Sample multiple stochastic responses to test consensus (disabled: requires an LLM provider with API key)."
                if is_none_provider
                else "Sample multiple stochastic responses to test consensus (SelfCheckGPT style)."
            ),
        )

        st.subheader("Retrieval Settings")
        allow_web = st.checkbox(
            "Allow Web Fallback",
            value=True,
            help="Query Wikipedia and DuckDuckGo when no context document is provided.",
        )

        with st.expander("Decision Cutoff Thresholds"):
            supported_cutoff = st.slider(
                "Supported Cutoff (≤)",
                min_value=0.0,
                max_value=0.50,
                value=0.35,
                step=0.05,
                help="Claims with hallucination score ≤ cutoff are classified Supported.",
            )
            contradicted_cutoff = st.slider(
                "Contradicted Cutoff (≥)",
                min_value=0.50,
                max_value=1.00,
                value=0.65,
                step=0.05,
                help="Claims with hallucination score ≥ cutoff are classified Contradicted.",
            )

    # Provider Notice based on actual instantiated provider class
    try:
        active_provider = get_llm_provider(provider_name, allow_mock_fallback=(provider_name == "mock"))
        is_mock_provider = (
            getattr(active_provider, "__class__", type(active_provider)).__name__ == "MockLLMProvider"
        )
        if is_mock_provider:
            st.warning(
                "⚠️ **MOCK PROVIDER ACTIVE**: Verifications and claim extractions are simulated for demo and unit testing. "
                "To run real evaluation with LLMs, configure an API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`) in your environment."
            )
        elif provider_name == "none":
            st.info(
                "ℹ️ **NLI-Only Mode Active (No API Key Required)**: Atomic claims are extracted via rules and verified against evidence using the DeBERTa-v3 cross-encoder. "
                "To enable LLM-as-a-Judge and Self-Consistency, add an API key (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY`) in environment secrets."
            )
    except ValueError as err:
        st.error(f"⚠️ **Provider Configuration Error**: {err}")

    # 2. Benchmark Sample Selector
    samples = load_sample_datasets()
    sample_options = ["Custom Input"] + list(samples.keys())

    selected_sample = st.selectbox(
        "📚 Load Benchmark Sample or Enter Custom:",
        options=sample_options,
        index=0,
    )

    # Manage form pre-fill
    default_q = ""
    default_r = ""
    default_c = ""
    sample_notes = ""

    if selected_sample != "Custom Input" and selected_sample in samples:
        item = samples[selected_sample]
        default_q = item.get("question", "")
        default_r = item.get("response", "")
        default_c = item.get("context", "")
        sample_notes = item.get("notes", "")

    if sample_notes:
        st.info(f"**Sample Note**: {sample_notes}")

    # 3. Inputs
    col_input_left, col_input_right = st.columns([1, 1])

    with col_input_left:
        question_text = st.text_area(
            "User Question / Prompt:",
            value=default_q,
            height=90,
            placeholder="e.g. When did Apollo 11 land on the Moon?",
        )
        response_text = st.text_area(
            "LLM Response to Verify:",
            value=default_r,
            height=140,
            placeholder="e.g. Apollo 11 landed on the Moon in July 1969. The astronauts returned in 1971.",
        )

    with col_input_right:
        context_text = st.text_area(
            "Reference Context / Ground-Truth Document (Optional):",
            value=default_c,
            height=260,
            placeholder="Paste reference text or articles here. If omitted and Web Fallback is enabled, Wikipedia/web search will be used.",
        )

    run_button = st.button("🚀 Detect Hallucinations", type="primary", use_container_width=True)

    if run_button:
        if not response_text.strip():
            st.error("Please provide an LLM response to evaluate.")
            return

        with st.spinner("Analyzing claims, retrieving evidence, and evaluating veracity..."):
            pipeline = get_cached_pipeline(
                provider_name=provider_name,
                enable_nli=enable_nli,
                enable_judge=enable_judge,
                enable_self_consistency=enable_self_consistency,
                allow_web_fallback=allow_web,
                supported_cutoff=supported_cutoff,
                contradicted_cutoff=contradicted_cutoff,
            )

            report = pipeline.run(
                question=question_text,
                response=response_text,
                context=context_text,
            )

        st.success("Analysis complete!")

        # 4. Metric Cards
        st.subheader("📊 Evaluation Overview")
        col1, col2, col3, col4 = st.columns(4)

        score = report.overall_score
        if score >= contradicted_cutoff:
            score_status = "Likely Hallucinated"
            delta_color = "inverse"
        elif score <= supported_cutoff:
            score_status = "Factual / Supported"
            delta_color = "normal"
        else:
            score_status = "Unverifiable / Mixed"
            delta_color = "off"

        supported_count = sum(1 for c in report.claims if c.final_verdict == ClaimVerdict.SUPPORTED)
        contradicted_count = sum(1 for c in report.claims if c.final_verdict == ClaimVerdict.CONTRADICTED)
        unverifiable_count = sum(1 for c in report.claims if c.final_verdict == ClaimVerdict.UNVERIFIABLE)

        col1.metric("Overall Hallucination Score", f"{score:.2f}", score_status, delta_color=delta_color)
        col2.metric("Total Claims", f"{report.total_claims}")
        col3.metric("Supported Claims", f"{supported_count}")
        col4.metric("Flagged / Unverifiable", f"{contradicted_count} contra / {unverifiable_count} unv")

        # 5. Highlighted Response Spans
        st.subheader("🎯 Span Attribution (Color-Coded Response)")
        st.markdown(
            """
            <div style="margin-bottom: 0.5rem; font-size: 0.85rem;">
                <span style="background-color: #c8e6c9; color: #1b5e20; padding: 2px 8px; border-radius: 4px; font-weight: bold;">Supported</span>
                <span style="background-color: #fff9c4; color: #f57f17; padding: 2px 8px; border-radius: 4px; font-weight: bold; margin-left: 8px;">Unverifiable</span>
                <span style="background-color: #ffcdd2; color: #b71c1c; padding: 2px 8px; border-radius: 4px; font-weight: bold; margin-left: 8px;">Hallucinated / Contradicted</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        highlighted_html = build_highlighted_html(report)
        st.markdown(highlighted_html, unsafe_allow_html=True)

        # 6. Detailed Claim Breakdown Expanders
        st.subheader("📑 Claim Verification Details")
        if not report.claims:
            st.info("No atomic claims extracted from the response.")
        else:
            for cv in report.claims:
                verdict_badge = {
                    ClaimVerdict.SUPPORTED: "🟢 Supported",
                    ClaimVerdict.CONTRADICTED: "🔴 Contradicted",
                    ClaimVerdict.UNVERIFIABLE: "🟡 Unverifiable",
                }.get(cv.final_verdict, cv.final_verdict.value)

                safe_claim_title = escape_markdown_text(cv.claim.text)
                exp_title = f"{verdict_badge} | Claim: \"{safe_claim_title}\" (Score: {cv.hallucination_score:.2f})"
                with st.expander(exp_title):
                    if cv.claim.decontextualized_text and cv.claim.decontextualized_text != cv.claim.text:
                        st.caption(f"**Verified as**: *{escape_markdown_text(cv.claim.decontextualized_text)}*")
                    if cv.final_verdict == ClaimVerdict.UNVERIFIABLE:
                        st.info("ℹ️ Unverifiable = no evidence found, not false")
                    st.markdown(f"**Explanation**: {escape_markdown_text(cv.explanation)}")

                    # Show deciding sentence and Wikipedia URL if available
                    nli_res = cv.detector_results.get("nli")
                    if nli_res and nli_res.raw_scores.get("deciding_sentence"):
                        dec_sent = nli_res.raw_scores.get("deciding_sentence")
                        dec_url = nli_res.raw_scores.get("deciding_url")
                        st.markdown(f"**Deciding Sentence**: *\"{escape_markdown_text(dec_sent)}\"*")
                        if dec_url:
                            st.markdown(f"**Wikipedia Source**: [{escape_markdown_text(dec_url)}]({dec_url})")

                    col_left, col_right = st.columns([1, 1])

                    with col_left:
                        st.markdown("**Detector Consensus:**")
                        breakdown_data = []
                        for det_name, det_res in cv.detector_results.items():
                            breakdown_data.append({
                                "Detector": det_name,
                                "Verdict": det_res.verdict.value,
                                "Confidence": f"{det_res.confidence:.2f}",
                                "Explanation": det_res.explanation or "",
                            })
                        if breakdown_data:
                            st.table(breakdown_data)

                    with col_right:
                        st.markdown("**Retrieved Evidence:**")
                        if not cv.evidence:
                            st.caption("No evidence retrieved for this claim.")
                        else:
                            for idx, ev in enumerate(cv.evidence, 1):
                                is_truncated = len(ev.text) > 280
                                snippet = ev.text[:280] + ("..." if is_truncated else "")
                                safe_snippet = escape_markdown_text(snippet)
                                safe_source = escape_markdown_text(ev.source)
                                st.markdown(
                                    f"**{idx}. Source: `{safe_source}`** (Relevance: {ev.score:.2f})\n\n"
                                    f"> {safe_snippet}"
                                )

        # 7. Warnings Display
        warnings = report.metadata.get("warnings", [])
        if warnings:
            st.subheader("⚠️ Pipeline Warnings")
            for w in warnings:
                st.warning(w)

        # 8. Download JSON
        st.download_button(
            label="💾 Download Full Verification Report (JSON)",
            data=report.model_dump_json(indent=2),
            file_name="hallucination_report.json",
            mime="application/json",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
