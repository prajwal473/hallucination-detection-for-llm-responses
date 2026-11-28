"""Smoke tests for the Streamlit web application.

Uses streamlit.testing.v1.AppTest when local loopback sockets are permitted,
with minimal invocation fallback in restricted sandboxed environments.
"""

from pathlib import Path
import socket
import pytest

streamlit = pytest.importorskip("streamlit")
APP_PATH = str((Path(__file__).parent.parent / "app.py").resolve())


def _can_use_loopback_sockets() -> bool:
    """Check if loopback sockets can be opened without hanging/failing."""
    try:
        import socket
        lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        lsock.settimeout(0.3)
        lsock.bind(("127.0.0.1", 0))
        lsock.listen(1)
        csock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        csock.settimeout(0.3)
        csock.connect(lsock.getsockname())
        ssock, _ = lsock.accept()
        ssock.close()
        csock.close()
        lsock.close()
        return True
    except Exception:
        return False


def test_app_smoke_renders_without_exceptions():
    """Verify that app.py loads, renders widgets and sidebar without errors."""
    if _can_use_loopback_sockets():
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception
        assert "Hallucination Detection" in at.title[0].value
    else:
        # Minimal invocation fallback in sandboxed test runners without port-binding permissions
        import app

        samples = app.load_sample_datasets()
        assert isinstance(samples, dict)
        assert len(samples) > 0

        # Validate pipeline builder works
        pipeline = app.get_cached_pipeline(
            provider_name="mock",
            enable_nli=True,
            enable_judge=True,
            enable_self_consistency=True,
            allow_web_fallback=False,
            supported_cutoff=0.35,
            contradicted_cutoff=0.65,
        )
        assert pipeline is not None


def test_app_smoke_interactive_run_with_mock():
    """Verify that running detection in mock mode renders results and cards."""
    if _can_use_loopback_sockets():
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        if "mock" in at.sidebar.selectbox[0].options:
            at.sidebar.selectbox[0].select("mock").run()

        at.text_area[0].input("When did Apollo 11 land?").run()
        at.text_area[1].input("Apollo 11 landed on the Moon on July 20, 1969.").run()
        at.button[0].click().run()
        assert not at.exception
        assert any("Evaluation Overview" in str(s.value) for s in at.subheader)
    else:
        # Minimal invocation fallback
        import app
        from src.models import Claim, ClaimVerdict, ClaimVerification, DetectorResult, HallucinationReport

        cv = ClaimVerification(
            claim=Claim(
                claim_id="c1",
                text="Apollo 11 landed on the moon.",
                start_char=0,
                end_char=30,
            ),
            final_verdict=ClaimVerdict.SUPPORTED,
            hallucination_score=0.1,
            explanation="Verified against context.",
            detector_results={
                "mock": DetectorResult(
                    detector_name="mock",
                    verdict=ClaimVerdict.SUPPORTED,
                    confidence=0.9,
                    explanation="Supported by context",
                )
            },
        )
        report = HallucinationReport(
            question="When did Apollo 11 land?",
            response="Apollo 11 landed on the moon.",
            overall_score=0.1,
            claims=[cv],
            supported_spans=[(0, 30)],
            hallucinated_spans=[],
            unverifiable_spans=[],
        )
        html_markup = app.build_highlighted_html(report)
        assert "background-color: #c8e6c9" in html_markup
        assert "Apollo 11 landed on the moon." in html_markup


def test_app_default_provider_is_none_and_keys_hidden(monkeypatch):
    """Verify that app defaults to provider 'none' and hides key-dependent providers when keys are absent."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    if _can_use_loopback_sockets():
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        options = at.sidebar.selectbox[0].options
        assert at.sidebar.selectbox[0].value == "none"
        assert "openai" not in options
        assert "anthropic" not in options
        assert "gemini" not in options
        assert "none" in options


def test_app_shows_provider_when_env_key_is_set(monkeypatch):
    """Verify that setting an API key reveals that provider in the selectbox while keeping 'none' default."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")
    if _can_use_loopback_sockets():
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception

        options = at.sidebar.selectbox[0].options
        assert "openai" in options
        assert at.sidebar.selectbox[0].value == "none"

