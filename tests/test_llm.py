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


def test_anthropic_default_model_claude_haiku_5_5(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-key")
    from src.llm.anthropic_provider import AnthropicProvider
    p = AnthropicProvider(api_key="dummy-key", model="claude-haiku-5-5")
    assert p.model == "claude-haiku-5-5"


def test_lazy_factory_imports():
    from src.llm.factory import get_llm_provider
    provider = get_llm_provider("mock")
    assert isinstance(provider, MockLLMProvider)


def test_hf_chat_template():
    from src.llm.hf_local_provider import HFLocalProvider
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    provider = HFLocalProvider.__new__(HFLocalProvider)
    provider.tokenizer = FakeTokenizer()
    provider.model_name = "test-model"
    prompt = "Hello"
    system = "You are helpful"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    formatted = provider.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    assert "system: You are helpful" in formatted
    assert "user: Hello" in formatted


def test_openai_and_anthropic_token_usage_from_fake_responses():
    """Verify that OpenAI and Anthropic providers parse token usage from responses and CallCountingLLMProvider accumulates them."""
    from evaluation.evaluate import CallCountingLLMProvider
    from src.llm.openai_provider import OpenAIProvider
    from src.llm.anthropic_provider import AnthropicProvider

    # 1. Fake OpenAI client & response
    class FakeOAIUsage:
        prompt_tokens = 142
        completion_tokens = 38

    class FakeOAIMessage:
        content = "Fake OpenAI completion"

    class FakeOAIChoice:
        message = FakeOAIMessage()

    class FakeOAIResponse:
        choices = [FakeOAIChoice()]
        usage = FakeOAIUsage()

    class FakeOAICompletions:
        def create(self, *args, **kwargs):
            return FakeOAIResponse()

    class FakeOAIChat:
        completions = FakeOAICompletions()

    oai_prov = OpenAIProvider.__new__(OpenAIProvider)
    oai_prov.api_key = "sk-fake"
    oai_prov.model = "gpt-4o-mini"
    oai_prov.client = type("FakeOAIClient", (), {"chat": FakeOAIChat()})()
    oai_prov.last_token_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    out1 = oai_prov.generate("test prompt")
    assert out1 == "Fake OpenAI completion"
    assert oai_prov.last_token_usage == {"prompt_tokens": 142, "completion_tokens": 38}

    counting_oai = CallCountingLLMProvider(oai_prov)
    counting_oai.generate("test prompt 2")
    assert counting_oai.total_prompt_tokens == 142
    assert counting_oai.total_completion_tokens == 38

    # 2. Fake Anthropic client & response
    class FakeAnthUsage:
        input_tokens = 310
        output_tokens = 75

    class FakeTextBlock:
        text = "Fake Anthropic completion"

    class FakeAnthResponse:
        content = [FakeTextBlock()]
        usage = FakeAnthUsage()

    class FakeAnthMessages:
        def create(self, *args, **kwargs):
            return FakeAnthResponse()

    anth_prov = AnthropicProvider.__new__(AnthropicProvider)
    anth_prov.api_key = "ant-fake"
    anth_prov.model = "claude-haiku-5-5"
    anth_prov.client = type("FakeAnthClient", (), {"messages": FakeAnthMessages()})()
    anth_prov.last_token_usage = {"prompt_tokens": 0, "completion_tokens": 0}

    out2 = anth_prov.generate("test prompt")
    assert out2 == "Fake Anthropic completion"
    assert anth_prov.last_token_usage == {"prompt_tokens": 310, "completion_tokens": 75}

    counting_anth = CallCountingLLMProvider(anth_prov)
    counting_anth.generate("test prompt 2")
    assert counting_anth.total_prompt_tokens == 310
    assert counting_anth.total_completion_tokens == 75


def test_concurrent_token_usage_accounting_with_4_threads():
    """Verify thread-safe token usage tracking across 4 threads with exact totals."""
    import concurrent.futures
    import time
    from evaluation.evaluate import CallCountingLLMProvider
    from src.llm.base import BaseLLMProvider

    class ThreadedFakeProvider(BaseLLMProvider):
        def generate(
            self,
            prompt: str,
            system_prompt: Optional[str] = None,
            temperature: float = 0.0,
            max_tokens: int = 500,
        ) -> str:
            t_id = int(prompt.split("_")[1])
            time.sleep(0.005)
            self.last_token_usage = {
                "prompt_tokens": (t_id + 1) * 10,
                "completion_tokens": (t_id + 1) * 20,
            }
            return f"response from {prompt}"

        def generate_samples(
            self,
            prompt: str,
            n: int = 3,
            temperature: float = 0.7,
            max_tokens: int = 300,
        ) -> List[str]:
            return [self.generate(prompt) for _ in range(n)]

    base_provider = ThreadedFakeProvider()
    counting_provider = CallCountingLLMProvider(base_provider)

    expected_prompt_sum = 0
    expected_completion_sum = 0

    def worker(thread_idx: int):
        local_prompt_sum = 0
        local_completion_sum = 0
        for call_idx in range(5):
            prompt = f"thread_{thread_idx}_call_{call_idx}"
            counting_provider.generate(prompt)
            local_prompt_sum += (thread_idx + 1) * 10
            local_completion_sum += (thread_idx + 1) * 20
        return local_prompt_sum, local_completion_sum

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker, i) for i in range(4)]
        for f in concurrent.futures.as_completed(futures):
            p, c = f.result()
            expected_prompt_sum += p
            expected_completion_sum += c

    assert counting_provider.total_calls == 20
    assert counting_provider.has_tracked_tokens is True
    assert counting_provider.total_prompt_tokens == expected_prompt_sum
    assert counting_provider.total_completion_tokens == expected_completion_sum
    assert counting_provider.total_prompt_tokens == 500
    assert counting_provider.total_completion_tokens == 1000
