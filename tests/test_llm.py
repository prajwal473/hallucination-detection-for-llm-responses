"""Unit tests for the LLM abstraction layer, mock provider, and retry logic."""

from typing import List
import pytest

from src.llm.factory import get_llm_provider
from src.llm.mock import MockLLMProvider
from src.models import ClaimListPayload, ClaimVerdict, JudgeVerdictPayload
from src.utils.rate_limiter import with_retry


def test_mock_llm_raw_generate():
    provider = MockLLMProvider(default_response="Factual output.")
    res = provider.generate("Tell me a fact.")
    assert res == "Factual output."
    assert len(provider.call_history) == 1


def test_mock_llm_structured_claims_with_task_tag():
    provider = MockLLMProvider()
    prompt = '[TASK:CLAIM_EXTRACTION] Extract claims from Response: """The Earth revolves around the Sun. Water freezes at 0 degrees."""'
    payload = provider.generate_structured(
        prompt=prompt,
        response_model=ClaimListPayload,
    )
    assert isinstance(payload, ClaimListPayload)
    assert len(payload.claims) >= 1
    assert "Earth" in payload.claims[0].text or "Sun" in payload.claims[0].text


def test_mock_llm_structured_judge_verdict_with_task_tag():
    provider = MockLLMProvider()
    prompt = "[TASK:JUDGE] Judge claim. Claim: Paris is in France. Evidence: Paris is the capital of France."
    payload = provider.generate_structured(
        prompt=prompt,
        response_model=JudgeVerdictPayload,
    )
    assert isinstance(payload, JudgeVerdictPayload)
    assert payload.verdict == ClaimVerdict.SUPPORTED
    assert 0.0 <= payload.confidence <= 1.0


def test_mock_llm_judge_verdict_contradicted():
    provider = MockLLMProvider()
    prompt = "[TASK:JUDGE] [VERDICT:Contradicted] Claim: Paris is in Germany. Evidence: Paris is in France."
    payload = provider.generate_structured(
        prompt=prompt,
        response_model=JudgeVerdictPayload,
    )
    assert isinstance(payload, JudgeVerdictPayload)
    assert payload.verdict == ClaimVerdict.CONTRADICTED


def test_mock_llm_sample_generation():
    provider = MockLLMProvider()
    samples = provider.generate_samples("What is the capital of France?", n=3)
    assert len(samples) == 3
    assert all(isinstance(s, str) and len(s) > 0 for s in samples)


def test_llm_factory_fallback(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = get_llm_provider("openai", allow_mock_fallback=True)
    assert isinstance(provider, MockLLMProvider)


def test_retry_decorator_eventual_success():
    attempts = 0

    @with_retry(max_retries=3, initial_delay=0.01, backoff_factor=1.5, jitter=False)
    def flaky_function():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError("Transient network failure")
        return "Success"

    result = flaky_function()
    assert result == "Success"
    assert attempts == 3


def test_retry_decorator_max_retries_exceeded():
    @with_retry(max_retries=2, initial_delay=0.01, backoff_factor=1.5, jitter=False)
    def always_failing_function():
        raise TimeoutError("Persistent timeout")

    with pytest.raises(TimeoutError):
        always_failing_function()
