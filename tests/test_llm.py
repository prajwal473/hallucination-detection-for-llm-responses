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


def test_openai_import_is_lazy():
    """Verify that importing OpenAIProvider does not import the openai package into sys.modules."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from src.llm.openai_provider import OpenAIProvider\n"
        "assert 'openai' not in sys.modules, 'openai was unexpectedly imported!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Lazy import check failed:\n{res.stderr}"


def test_permanent_errors_not_retried_and_raise_provider_error(monkeypatch):
    """Verify permanent errors (401, 403, 400, 429 quota) make exactly 1 attempt and raise ProviderError."""
    from src.llm.base import ProviderError
    from src.llm.openai_provider import OpenAIProvider
    from src.llm.anthropic_provider import AnthropicProvider

    monkeypatch.setattr("time.sleep", lambda s: None)

    # 1. OpenAI 401 Unauthorized
    calls_401 = 0
    class Client401:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_401
                    calls_401 += 1
                    err = Exception("Incorrect API key provided")
                    err.status_code = 401
                    raise err

    prov_401 = OpenAIProvider.__new__(OpenAIProvider)
    prov_401.api_key = "sk-fake"
    prov_401.model = "gpt-4o-mini"
    prov_401.client = Client401()
    with pytest.raises(ProviderError) as exc_info:
        prov_401.generate("test")
    assert calls_401 == 1
    assert "authentication/authorization" in str(exc_info.value).lower()

    # 2. OpenAI 403 Forbidden
    calls_403 = 0
    class Client403:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_403
                    calls_403 += 1
                    err = Exception("Country or region not supported")
                    err.status_code = 403
                    raise err

    prov_403 = OpenAIProvider.__new__(OpenAIProvider)
    prov_403.api_key = "sk-fake"
    prov_403.model = "gpt-4o-mini"
    prov_403.client = Client403()
    with pytest.raises(ProviderError) as exc_info:
        prov_403.generate("test")
    assert calls_403 == 1
    assert "authentication/authorization" in str(exc_info.value).lower()

    # 3. OpenAI 400 Bad Request
    calls_400 = 0
    class Client400:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_400
                    calls_400 += 1
                    err = Exception("Invalid max_tokens value")
                    err.status_code = 400
                    raise err

    prov_400 = OpenAIProvider.__new__(OpenAIProvider)
    prov_400.api_key = "sk-fake"
    prov_400.model = "gpt-4o-mini"
    prov_400.client = Client400()
    with pytest.raises(ProviderError) as exc_info:
        prov_400.generate("test")
    assert calls_400 == 1
    assert "bad request" in str(exc_info.value).lower()

    # 4. OpenAI 429 Insufficient Quota
    calls_quota_oai = 0
    class ClientQuotaOAI:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_quota_oai
                    calls_quota_oai += 1
                    err = Exception("You exceeded your current quota, please check your plan and billing details.")
                    err.status_code = 429
                    err.code = "insufficient_quota"
                    raise err

    prov_quota_oai = OpenAIProvider.__new__(OpenAIProvider)
    prov_quota_oai.api_key = "sk-fake"
    prov_quota_oai.model = "gpt-4o-mini"
    prov_quota_oai.client = ClientQuotaOAI()
    with pytest.raises(ProviderError) as exc_info:
        prov_quota_oai.generate("test")
    assert calls_quota_oai == 1
    assert str(exc_info.value) == "OpenAI quota exhausted: add credits at https://platform.openai.com/account/billing"

    # 5. Anthropic 429 No Credits
    calls_quota_anth = 0
    class ClientQuotaAnth:
        class messages:
            @staticmethod
            def create(*args, **kwargs):
                nonlocal calls_quota_anth
                calls_quota_anth += 1
                err = Exception("Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.")
                err.status_code = 429
                raise err

    prov_quota_anth = AnthropicProvider.__new__(AnthropicProvider)
    prov_quota_anth.api_key = "sk-ant"
    prov_quota_anth.model = "claude-haiku-5-5"
    prov_quota_anth.client = ClientQuotaAnth()
    with pytest.raises(ProviderError) as exc_info:
        prov_quota_anth.generate("test")
    assert calls_quota_anth == 1
    assert str(exc_info.value) == "Anthropic quota exhausted: add credits at https://console.anthropic.com/settings/billing"


def test_transient_errors_retried_three_times(monkeypatch):
    """Verify transient errors (429 without quota, timeouts, connection errors, 5xx) make exactly 3 attempts."""
    from src.llm.openai_provider import OpenAIProvider

    monkeypatch.setattr("time.sleep", lambda s: None)

    # 1. 429 Rate Limit without quota
    calls_429 = 0
    class Client429:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_429
                    calls_429 += 1
                    err = Exception("Rate limit reached for requests per minute: 60")
                    err.status_code = 429
                    raise err

    prov_429 = OpenAIProvider.__new__(OpenAIProvider)
    prov_429.api_key = "sk-fake"
    prov_429.model = "gpt-4o-mini"
    prov_429.client = Client429()
    with pytest.raises(Exception):
        prov_429.generate("test")
    assert calls_429 == 3

    # 2. Timeout error
    calls_timeout = 0
    class ClientTimeout:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_timeout
                    calls_timeout += 1
                    raise TimeoutError("Read timed out")

    prov_timeout = OpenAIProvider.__new__(OpenAIProvider)
    prov_timeout.api_key = "sk-fake"
    prov_timeout.model = "gpt-4o-mini"
    prov_timeout.client = ClientTimeout()
    with pytest.raises(TimeoutError):
        prov_timeout.generate("test")
    assert calls_timeout == 3

    # 3. Connection error
    calls_conn = 0
    class ClientConn:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_conn
                    calls_conn += 1
                    raise ConnectionError("Connection refused by peer")

    prov_conn = OpenAIProvider.__new__(OpenAIProvider)
    prov_conn.api_key = "sk-fake"
    prov_conn.model = "gpt-4o-mini"
    prov_conn.client = ClientConn()
    with pytest.raises(ConnectionError):
        prov_conn.generate("test")
    assert calls_conn == 3

    # 4. 500 Internal Server Error
    calls_500 = 0
    class Client500:
        class chat:
            class completions:
                @staticmethod
                def create(*args, **kwargs):
                    nonlocal calls_500
                    calls_500 += 1
                    err = Exception("The server encountered an internal error and was unable to complete your request.")
                    err.status_code = 500
                    raise err

    prov_500 = OpenAIProvider.__new__(OpenAIProvider)
    prov_500.api_key = "sk-fake"
    prov_500.model = "gpt-4o-mini"
    prov_500.client = Client500()
    with pytest.raises(Exception):
        prov_500.generate("test")
    assert calls_500 == 3


def test_gemini_missing_api_key_or_model_raises_clear_error(monkeypatch):
    """Verify GeminiProvider raises clear ValueError if GEMINI_API_KEY or GEMINI_MODEL is unset."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    from src.llm.gemini_provider import GeminiProvider
    from src.llm.factory import get_llm_provider

    # Missing API key
    with pytest.raises(ValueError) as exc1:
        GeminiProvider(model="gemini-2.5-flash")
    assert "GEMINI_API_KEY" in str(exc1.value)

    # Missing Model (no hardcoded default)
    with pytest.raises(ValueError) as exc2:
        GeminiProvider(api_key="fake-gemini-key")
    assert "GEMINI_MODEL" in str(exc2.value)

    # Factory strict resolution (no mock fallback)
    with pytest.raises(ValueError) as exc3:
        get_llm_provider("gemini", allow_mock_fallback=False)
    assert "GEMINI_API_KEY" in str(exc3.value)


def test_gemini_import_is_lazy():
    """Verify that importing GeminiProvider does not import the google-genai package into sys.modules."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from src.llm.gemini_provider import GeminiProvider\n"
        "assert 'google.genai' not in sys.modules, 'google.genai was unexpectedly imported!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"Lazy import check failed:\n{res.stderr}"


def test_gemini_success_and_usage_summing():
    """Verify GeminiProvider generate and generate_samples token usage summing with a fake client."""
    from src.llm.gemini_provider import GeminiProvider

    class FakeUsage:
        prompt_token_count = 42
        candidates_token_count = 18

    class FakeResponse:
        text = "Factually verified Gemini answer"
        usage_metadata = FakeUsage()

    class FakeModels:
        @staticmethod
        def generate_content(*args, **kwargs):
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    prov = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=FakeClient())

    # 1. Single generate call
    out = prov.generate("Verify this claim")
    assert out == "Factually verified Gemini answer"
    assert prov.last_token_usage == {"prompt_tokens": 42, "completion_tokens": 18}

    # 2. generate_samples (loop n calls, summing token usage)
    samples = prov.generate_samples("Sample prompt", n=3)
    assert len(samples) == 3
    assert all(s == "Factually verified Gemini answer" for s in samples)
    assert prov.last_token_usage == {"prompt_tokens": 126, "completion_tokens": 54}

    # 3. None usage metadata reports None
    class FakeNoUsageResponse:
        text = "Answer without usage metadata"
        usage_metadata = None

    class FakeNoUsageModels:
        @staticmethod
        def generate_content(*args, **kwargs):
            return FakeNoUsageResponse()

    prov_no_usage = GeminiProvider(
        api_key="fake-key",
        model="gemini-2.5-flash",
        client=type("NoUsageClient", (), {"models": FakeNoUsageModels()})(),
    )
    prov_no_usage.generate("Prompt")
    assert prov_no_usage.last_token_usage is None


def test_gemini_permanent_errors_one_attempt(monkeypatch):
    """Verify auth/400 and daily-quota errors make exactly 1 attempt and raise ProviderError."""
    from src.llm.base import ProviderError
    from src.llm.gemini_provider import GeminiProvider

    monkeypatch.setattr("time.sleep", lambda s: None)

    # 1. Auth 401 / API_KEY_INVALID
    calls_401 = 0
    class Client401:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_401
                calls_401 += 1
                err = Exception("API_KEY_INVALID: API key not valid. Please pass a valid API key.")
                err.status_code = 401
                raise err

    prov_401 = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=Client401())
    with pytest.raises(ProviderError) as exc401:
        prov_401.generate("test")
    assert calls_401 == 1
    assert "authentication/authorization" in str(exc401.value).lower()

    # 2. Bad Request 400 / INVALID_ARGUMENT
    calls_400 = 0
    class Client400:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_400
                calls_400 += 1
                err = Exception("INVALID_ARGUMENT: Value for max_output_tokens is out of range.")
                err.status_code = 400
                raise err

    prov_400 = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=Client400())
    with pytest.raises(ProviderError) as exc400:
        prov_400.generate("test")
    assert calls_400 == 1
    assert "bad request" in str(exc400.value).lower()

    # 3. Daily quota exhaustion (RESOURCE_EXHAUSTED: requests per day)
    calls_quota = 0
    class ClientDailyQuota:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_quota
                calls_quota += 1
                err = Exception("RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'Generate Content API requests per day'")
                err.status_code = 429
                raise err

    prov_quota = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientDailyQuota())
    with pytest.raises(ProviderError) as exc_quota:
        prov_quota.generate("test")
    assert calls_quota == 1
    assert "Gemini daily free-tier quota exhausted for gemini-2.5-flash" in str(exc_quota.value)
    assert "try another model or tomorrow" in str(exc_quota.value)


def test_gemini_transient_errors_three_attempts(monkeypatch):
    """Verify per-minute rate limits (429/RESOURCE_EXHAUSTED), 5xx, and timeouts retry with backoff for 3 attempts (5 for 503)."""
    from src.llm.gemini_provider import GeminiProvider

    monkeypatch.setattr("time.sleep", lambda s: None)

    # 1. Per-minute rate limit (RESOURCE_EXHAUSTED: requests per minute)
    calls_rpm = 0
    class ClientRPM:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_rpm
                calls_rpm += 1
                err = Exception("RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'Generate Content API requests per minute'")
                err.status_code = 429
                raise err

    prov_rpm = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientRPM())
    with pytest.raises(Exception):
        prov_rpm.generate("test")
    assert calls_rpm == 3

    # 2. 503 Service Unavailable / Overloaded gets 5 attempts
    calls_503 = 0
    class Client503:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_503
                calls_503 += 1
                err = Exception("503 UNAVAILABLE: The model is overloaded. Please try again later.")
                err.status_code = 503
                raise err

    prov_503 = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=Client503())
    with pytest.raises(Exception):
        prov_503.generate("test")
    assert calls_503 == 5

    # 3. Timeout / DEADLINE_EXCEEDED
    calls_timeout = 0
    class ClientTimeout:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_timeout
                calls_timeout += 1
                raise TimeoutError("DEADLINE_EXCEEDED: The operation did not complete in time.")

    prov_timeout = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientTimeout())
    with pytest.raises(TimeoutError):
        prov_timeout.generate("test")
    assert calls_timeout == 3


def test_gemini_requests_per_minute_throttle():
    """Verify RequestThrottler enforces request spacing when configured."""
    from src.utils.rate_limiter import RequestThrottler

    sleeps: List[float] = []

    def fake_sleep(duration: float):
        sleeps.append(duration)

    throttler = RequestThrottler(max_requests_per_minute=60)  # 1 request per second
    assert throttler.interval == 1.0

    # First call: no prior call, no sleep
    throttler.acquire()
    assert len(sleeps) == 0

    # Second call immediately after: should sleep
    orig_sleep = import_time_sleep()
    try:
        import time
        time.sleep = fake_sleep
        throttler.acquire()
        assert len(sleeps) == 1
        assert 0.0 < sleeps[0] <= 1.0
    finally:
        import time
        time.sleep = orig_sleep


def import_time_sleep():
    import time
    return time.sleep


def test_gemini_resolve_model_name(monkeypatch):
    """Verify resolve_model_name handles Gemini with CLI flag > GEMINI_MODEL > config."""
    from evaluation.evaluate import resolve_model_name
    from src.config import AppConfig

    # 1. CLI flag takes highest precedence
    m1 = resolve_model_name("gemini", model_arg="gemini-custom-pro")
    assert m1 == "gemini-custom-pro"

    # 2. GEMINI_MODEL environment variable
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    m2 = resolve_model_name("gemini")
    assert m2 == "gemini-2.5-flash"

    # 3. Config fallback
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    cfg = AppConfig()
    cfg.claim_extraction.llm.model = "gemini-config-model"
    m3 = resolve_model_name("gemini", config=cfg)
    assert m3 == "gemini-config-model"

    # 4. If all unset: raises clear ValueError (no hardcoded default)
    cfg.claim_extraction.llm.model = None
    with pytest.raises(ValueError) as exc:
        resolve_model_name("gemini", config=cfg)
    assert "GEMINI_MODEL" in str(exc.value)


def test_gemini_retry_delay_parsed_and_slept(monkeypatch):
    """Verify that 429/RESOURCE_EXHAUSTED with retryDelay parses the delay, sleeps delay+jitter, and retries."""
    from src.llm.gemini_provider import GeminiProvider

    sleep_durations: List[float] = []

    def mock_sleep(d: float):
        sleep_durations.append(d)

    monkeypatch.setattr("time.sleep", mock_sleep)

    call_count = 0
    class ClientRetryDelay:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    err = Exception("RESOURCE_EXHAUSTED: Rate limit exceeded. Please retry after 15.0s. [retryDelay: 15s]")
                    err.status_code = 429
                    raise err
                resp = type("Resp", (), {"text": "Success after retry", "usage_metadata": None})()
                return resp

    prov = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientRetryDelay())
    res = prov.generate("Hello")
    assert res == "Success after retry"
    assert call_count == 2
    assert len(sleep_durations) == 1
    # Slept at least 15.0s (15.0 + jitter in [0.5, 1.5])
    assert 15.0 <= sleep_durations[0] <= 17.0


def test_gemini_usage_metadata_dict():
    """Verify GeminiProvider handles usage_metadata returned as a dict."""
    from src.llm.gemini_provider import GeminiProvider

    class FakeDictResponse:
        text = "Dict usage answer"
        usage_metadata = {
            "prompt_token_count": 88,
            "candidates_token_count": 22,
        }

    class FakeDictClient:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                return FakeDictResponse()

    prov = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=FakeDictClient())
    out = prov.generate("Test prompt")
    assert out == "Dict usage answer"
    assert prov.last_token_usage == {"prompt_tokens": 88, "completion_tokens": 22}


def test_gemini_throttler_in_generate_samples_and_threads(monkeypatch):
    """Verify throttle applies to each call in generate_samples and across threads."""
    import concurrent.futures
    from src.llm.gemini_provider import GeminiProvider
    from src.utils.rate_limiter import RequestThrottler

    acquire_calls = 0
    real_acquire = RequestThrottler.acquire

    def counting_acquire(self):
        nonlocal acquire_calls
        acquire_calls += 1
        return real_acquire(self)

    monkeypatch.setattr(RequestThrottler, "acquire", counting_acquire)
    monkeypatch.setattr("time.sleep", lambda s: None)

    class DummyClient:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                return type("Resp", (), {"text": "ok", "usage_metadata": None})()

    prov = GeminiProvider(
        api_key="fake-key",
        model="gemini-2.5-flash",
        client=DummyClient(),
        max_requests_per_minute=60,
    )

    # 1. generate_samples with n=3 must invoke throttler.acquire 3 times
    acquire_calls = 0
    prov.generate_samples("prompt", n=3)
    assert acquire_calls == 3

    # 2. Concurrent calls from multiple threads each acquire throttle
    acquire_calls = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(prov.generate, f"prompt_{i}") for i in range(4)]
        concurrent.futures.wait(futures)

    assert acquire_calls == 4


def test_gemini_exact_429_quota_id_perday_and_delay_cap(monkeypatch):
    """Verify Gemini error classification:
    1. Checks quotaId/message for 'PerDay' / 'per day' FIRST => 1 attempt, no sleep, clear ProviderError.
    2. Parsed retry delay exceeding 120s => raises ProviderError without sleeping.
    3. Per-minute 429 with retryDelay <= 120s => retries with backoff.
    """
    from src.llm.base import ProviderError
    from src.llm.gemini_provider import GeminiProvider

    sleep_calls: List[float] = []

    def mock_sleep(d: float):
        sleep_calls.append(d)

    monkeypatch.setattr("time.sleep", mock_sleep)

    # 1. Exact 429 text with quotaId: 'GenerateRequestsPerDayPerProjectPerModel' and retryDelay: '75200s'
    calls_daily = 0
    class ClientExactDaily:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_daily
                calls_daily += 1
                err = Exception(
                    "429 RESOURCE_EXHAUSTED: Quota exceeded for quota metric 'Generate Content API requests per day' "
                    "and limit 'GenerateRequestsPerDayPerProjectPerModel' of service 'generativelanguage.googleapis.com' "
                    "[quotaId: 'GenerateRequestsPerDayPerProjectPerModel', retryDelay: '75200s']"
                )
                err.status_code = 429
                raise err

    prov_daily = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientExactDaily())
    with pytest.raises(ProviderError) as exc_daily:
        prov_daily.generate("test")

    # daily => 1 attempt, NO sleep
    assert calls_daily == 1
    assert len(sleep_calls) == 0
    expected_msg = (
        "Gemini daily free-tier quota exhausted for gemini-2.5-flash; "
        "resets in ~21h; try another model or tomorrow"
    )
    assert str(exc_daily.value) == expected_msg

    # 2. Parsed retry delay exceeds 120s cap => raise ProviderError instead of sleeping
    calls_capped = 0
    class ClientDelayCap:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_capped
                calls_capped += 1
                err = Exception("429 RESOURCE_EXHAUSTED: Rate limit exceeded. [retryDelay: '250s']")
                err.status_code = 429
                raise err

    prov_capped = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientDelayCap())
    with pytest.raises(ProviderError) as exc_capped:
        prov_capped.generate("test")

    assert calls_capped == 1
    assert len(sleep_calls) == 0
    assert "exceeds" in str(exc_capped.value).lower() or "quota exhausted" in str(exc_capped.value).lower()

    # 3. Per-minute 429 (retryDelay <= 120s) => transient retry
    calls_pm = 0
    class ClientPerMinute:
        class models:
            @staticmethod
            def generate_content(*args, **kwargs):
                nonlocal calls_pm
                calls_pm += 1
                if calls_pm == 1:
                    err = Exception(
                        "429 RESOURCE_EXHAUSTED: Quota exceeded for quotaId: 'GenerateRequestsPerMinutePerProjectPerModel' "
                        "[retryDelay: '10s']"
                    )
                    err.status_code = 429
                    raise err
                return type("Resp", (), {"text": "recovered_pm", "usage_metadata": None})()

    prov_pm = GeminiProvider(api_key="fake-key", model="gemini-2.5-flash", client=ClientPerMinute())
    res_pm = prov_pm.generate("test")
    assert res_pm == "recovered_pm"
    assert calls_pm == 2
    assert len(sleep_calls) == 1
    assert 10.0 <= sleep_calls[0] <= 12.0


def test_none_llm_provider():
    """Verify NoneLLMProvider raises on any generate call and factory resolves it."""
    from src.llm.base import NoneLLMProvider
    from src.llm.factory import get_llm_provider

    prov = get_llm_provider("none")
    assert isinstance(prov, NoneLLMProvider)
    assert prov.provider_name == "none"

    with pytest.raises(RuntimeError) as exc1:
        prov.generate("prompt")
    assert "NLI-only, no LLM" in str(exc1.value)

    with pytest.raises(RuntimeError) as exc2:
        prov.generate_samples("prompt", n=2)
    assert "NLI-only, no LLM" in str(exc2.value)




