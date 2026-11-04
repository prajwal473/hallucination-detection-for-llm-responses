"""Unit and integration tests for the detect.py command-line interface."""

from io import StringIO
import json
import pytest
from unittest.mock import patch

from detect import main
from src.models import HallucinationReport


def test_cli_help():
    code = main(["--help"])
    assert code == 0


def test_detect_import_does_not_load_heavy_modules():
    """Verify that importing detect does not import torch or other heavy modules into sys.modules."""
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "-c",
        (
            "import sys\n"
            "import detect\n"
            "assert 'torch' not in sys.modules, 'torch was unexpectedly imported'\n"
            "assert 'transformers' not in sys.modules, 'transformers was unexpectedly imported'\n"
            "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers was unexpectedly imported'\n"
            "assert 'faiss' not in sys.modules, 'faiss was unexpectedly imported'\n"
            "assert 'sklearn' not in sys.modules, 'sklearn was unexpectedly imported'\n"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Import check failed:\n{res.stderr}"


def test_cli_missing_required_args():
    # Missing --response or --response-file
    code = main(["--question", "Where is Paris?"])
    assert code == 2


def test_cli_missing_question():
    code = main(["--response", "Paris is in France."])
    assert code == 2


def test_cli_nonexistent_response_file(tmp_path):
    nonexistent = tmp_path / "does_not_exist.txt"
    code = main([
        "--question", "Where is Paris?",
        "--response-file", str(nonexistent),
    ])
    assert code == 2


def test_cli_nonexistent_context_file(tmp_path):
    nonexistent = tmp_path / "no_context.txt"
    code = main([
        "--question", "Where is Paris?",
        "--response", "Paris is in France.",
        "--context-file", str(nonexistent),
    ])
    assert code == 2


def test_cli_missing_api_key_exits_code_2(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main([
        "--question", "Where is Paris?",
        "--response", "Paris is in France.",
        "--provider", "openai",
        "--no-web",
    ])
    assert code == 2


def test_cli_gemini_missing_api_key_exits_code_2(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    code = main([
        "--question", "Where is Paris?",
        "--response", "Paris is in France.",
        "--provider", "gemini",
        "--no-web",
    ])
    assert code == 2


def test_cli_json_output_validates_schema(capsys):
    argv = [
        "--question", "What is the capital of France?",
        "--response", "Paris is the capital of France.",
        "--provider", "mock",
        "--no-web",
        "--json",
    ]
    code = main(argv)
    assert code == 0

    captured = capsys.readouterr()
    stdout_text = captured.out.strip()
    assert len(stdout_text) > 0

    # Validate output deserializes into HallucinationReport
    report_dict = json.loads(stdout_text)
    report = HallucinationReport.model_validate(report_dict)
    assert report.question == "What is the capital of France?"
    assert "Paris is the capital of France." in report.response
    assert isinstance(report.overall_score, float)
    assert 0.0 <= report.overall_score <= 1.0


def test_cli_stdin_pipe(capsys):
    stdin_content = "The Moon orbits the Earth every 27.3 days."
    argv = [
        "--question", "Does the Moon orbit Earth?",
        "--response", "-",
        "--provider", "mock",
        "--no-web",
        "--json",
    ]

    with patch("sys.stdin", StringIO(stdin_content)):
        code = main(argv)
    assert code == 0

    captured = capsys.readouterr()
    report_dict = json.loads(captured.out.strip())
    report = HallucinationReport.model_validate(report_dict)
    assert report.response == stdin_content


def test_cli_rich_human_output_and_mock_banner(capsys):
    argv = [
        "--question", "Tell me about gravity.",
        "--response", "Gravity pulls objects toward massive centers.",
        "--provider", "mock",
        "--no-web",
    ]
    code = main(argv)
    assert code == 0

    captured = capsys.readouterr()
    # Check that human-facing sections and mock banner appear
    out = captured.out
    assert "MOCK PROVIDER ACTIVE" in out
    assert "Evaluation Summary" in out
    assert "Span Attribution" in out


def test_cli_permanent_provider_error_exits_code_2(capsys):
    """Verify that detect.py exits with code 2 on permanent ProviderError without producing a report."""
    from src.llm.base import ProviderError

    def fake_pipeline_run(*args, **kwargs):
        raise ProviderError("OpenAI quota exhausted: add credits at https://platform.openai.com/account/billing")

    with patch("src.pipeline.HallucinationDetector.run", side_effect=fake_pipeline_run):
        code = main([
            "--question", "What is quantum gravity?",
            "--response", "Quantum gravity combines GR and QM.",
            "--provider", "mock",
            "--no-web",
        ])

    assert code == 2
    captured = capsys.readouterr()
    combined = captured.err + captured.out
    assert "OpenAI quota exhausted: add credits at https://platform.openai.com/account/billing" in combined
    assert "Evaluation Summary" not in captured.out

