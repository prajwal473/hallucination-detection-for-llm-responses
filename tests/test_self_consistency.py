"""Unit tests for SelfCheckGPT-style self-consistency detector."""

from typing import List, Tuple
import pytest
from src.detectors.self_consistency import SelfConsistencyDetector
from src.llm.base import BaseLLMProvider
from src.llm.mock import MockLLMProvider
from src.models import Claim, ClaimVerdict, Evidence


def make_claim(text: str = "The speed of light is 300,000 km/s.", claim_id: str = "c0") -> Claim:
    return Claim(claim_id=claim_id, text=text, start_char=0, end_char=len(text))


def test_self_consistency_missing_question():
    mock_llm = MockLLMProvider()
    detector = SelfConsistencyDetector(llm_provider=mock_llm)
    claim = make_claim()

    # Empty question
    res = detector.detect(claim, evidence=[], question="")
    assert res.verdict == ClaimVerdict.UNVERIFIABLE
    assert res.confidence == 0.0
    assert "requires a valid original question" in res.explanation


def test_self_consistency_disabled():
    mock_llm = MockLLMProvider()
    detector = SelfConsistencyDetector(llm_provider=mock_llm, enabled=False)
    claim = make_claim()

    res = detector.detect(claim, evidence=[], question="What is the speed of light?")
    assert res.verdict == ClaimVerdict.UNVERIFIABLE
    assert res.confidence == 0.0
    assert "disabled in configuration" in res.explanation


def test_self_consistency_cache_hit(tmp_path):
    call_count = 0

    class TrackingMock(MockLLMProvider):
        def generate_samples(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            return ["Sample answer 1", "Sample answer 2", "Sample answer 3"]

    mock_llm = TrackingMock()
    cache_dir = tmp_path / "sc_cache"
    detector = SelfConsistencyDetector(
        llm_provider=mock_llm,
        num_samples=3,
        cache_dir=str(cache_dir),
        sample_scorer=lambda c, s: (ClaimVerdict.SUPPORTED, 0.9),
    )

    claim = make_claim()
    question = "What is light speed?"

    # First run: cache miss, LLM generate_samples called
    res1 = detector.detect(claim, evidence=[], question=question)
    assert call_count == 1

    # Second run with same question: disk cache hit, LLM NOT called again!
    res2 = detector.detect(claim, evidence=[], question=question)
    assert call_count == 1  # Still 1!


def test_self_consistency_consensus_calculation(tmp_path):
    # Inject 3 samples and custom scorer
    samples = [
        "Light travels at roughly 300,000 km per second in a vacuum.",
        "The speed of light is approximately 300,000 kilometers per second.",
        "Sound travels at 343 meters per second.",
    ]

    mock_llm = MockLLMProvider()
    mock_llm.generate_samples = lambda prompt, n, temperature, max_tokens=300: samples

    def custom_scorer(claim: Claim, sample_text: str) -> Tuple[ClaimVerdict, float]:
        if "300,000" in sample_text:
            return (ClaimVerdict.SUPPORTED, 0.95)
        return (ClaimVerdict.UNVERIFIABLE, 0.10)

    detector = SelfConsistencyDetector(
        llm_provider=mock_llm,
        num_samples=3,
        consistency_threshold=0.60,
        cache_dir=str(tmp_path / "consensus_cache"),
        sample_scorer=custom_scorer,
    )

    claim = make_claim("Speed of light is 300,000 km/s.")
    res = detector.detect(claim, evidence=[], question="What is light speed?")

    # 2 out of 3 samples support the claim: 2/3 = 0.67 >= 0.60 -> Supported
    assert res.verdict == ClaimVerdict.SUPPORTED
    assert pytest.approx(res.confidence, 0.01) == 2 / 3
    assert res.raw_scores["support_fraction"] == pytest.approx(2 / 3, 0.01)


def test_self_consistency_thread_pool_deduplication(tmp_path):
    call_count = 0
    import time
    from concurrent.futures import ThreadPoolExecutor

    class CountingLLM(BaseLLMProvider):
        def generate(self, prompt: str, **kwargs) -> str:
            return ""

        def generate_structured(self, prompt: str, output_schema, **kwargs):
            return output_schema()

        def generate_samples(self, prompt: str, n: int = 3, **kwargs) -> List[str]:
            nonlocal call_count
            call_count += 1
            # Simulate a small delay so concurrent threads race
            time.sleep(0.05)
            return [f"Sample response {i} about physics" for i in range(n)]

    counting_llm = CountingLLM()

    detector = SelfConsistencyDetector(
        llm_provider=counting_llm,
        num_samples=3,
        consistency_threshold=0.60,
        cache_dir=str(tmp_path / "dedup_cache"),
        sample_scorer=lambda claim, sample: (ClaimVerdict.SUPPORTED, 0.9),
    )

    claims = [make_claim(f"Physics claim number {i}", claim_id=f"c{i}") for i in range(6)]
    question = "Explain modern physics concepts."

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(detector.detect, c, [], question) for c in claims]
        results = [f.result() for f in futures]

    assert len(results) == 6
    assert all(r.verdict == ClaimVerdict.SUPPORTED for r in results)
    assert call_count == 1, f"Expected generate_samples to be called exactly once, got {call_count}"

