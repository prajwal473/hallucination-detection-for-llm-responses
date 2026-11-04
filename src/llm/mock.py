"""Mock LLM Provider for offline testing and deterministic unit test execution."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, TypeVar
from pydantic import BaseModel

from src.llm.base import BaseLLMProvider

T = TypeVar("T", bound=BaseModel)

DEFAULT_MOCK_SENTINEL = "Mock generation response."


class MockLLMProvider(BaseLLMProvider):
    """Predictable, zero-dependency mock LLM provider for unit tests and offline demo."""

    def __init__(
        self,
        canned_responses: Optional[Dict[str, str]] = None,
        default_response: str = DEFAULT_MOCK_SENTINEL,
        simulate_error: Optional[Exception] = None,
    ) -> None:
        self.canned_responses = canned_responses or {}
        self.default_response = default_response
        self.simulate_error = simulate_error
        self.call_history: List[Dict[str, Any]] = []
        self.last_token_usage = None

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        self.call_history.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        self.last_token_usage = {
            "prompt_tokens": max(1, len(prompt.split()) * 2),
            "completion_tokens": max(1, len(self.default_response.split()) * 2),
        }

        if self.simulate_error is not None:
            raise self.simulate_error

        # 1. Canned responses checked first (exact or substring)
        for key, value in self.canned_responses.items():
            if key in prompt or (system_prompt and key in system_prompt):
                return value

        # 2. If a custom default_response was provided by the test, prioritize it
        if self.default_response != DEFAULT_MOCK_SENTINEL:
            return self.default_response

        # 3. Explicit malformed JSON flag for resilience testing
        if "[MOCK_MALFORMED_JSON]" in prompt or "[MOCK_MALFORMED_JSON]" in (system_prompt or ""):
            return "This is malformed, not valid JSON."

        # 4. Explicit task tag: [TASK:CLAIM_EXTRACTION]
        if "[TASK:CLAIM_EXTRACTION]" in prompt or "[TASK:CLAIM_EXTRACTION]" in (system_prompt or ""):
            # Parse only within explicit <response>...</response> block to avoid few-shot examples
            resp_match = re.search(r"<response>(.*?)</response>", prompt, re.DOTALL)
            if resp_match:
                text_to_split = resp_match.group(1).strip()
            else:
                # Fallback if no tags present
                resp_fallback = re.search(r"Response:\s*\"\"\"(.*?)\"\"\"", prompt, re.DOTALL)
                text_to_split = resp_fallback.group(1).strip() if resp_fallback else prompt

            text_to_split = re.sub(r"\[TASK:[A-Z_]+\]", "", text_to_split).strip()

            # Find corresponding question if present in the prompt
            q_match = re.search(r"Q:\s*(.*?)(?:\nA:|\s*<response>)", prompt, re.DOTALL)
            q_text = q_match.group(1).strip() if q_match else ""

            # If response is a short bare phrase and we have a question, verbalize
            words = text_to_split.split()
            if q_text and len(words) < 8 and not text_to_split.endswith((".", "!", "?")):
                claims_data = [{
                    "text": f"The answer to '{q_text}' is {text_to_split}.",
                    "substring": text_to_split,
                }]
                return json.dumps({"claims": claims_data})

            # Otherwise split response by sentences
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text_to_split) if s.strip()]
            if not sentences and text_to_split:
                sentences = [text_to_split]

            claims_data = [{"text": s, "substring": s} for s in sentences]
            return json.dumps({"claims": claims_data})

        # 5. Explicit task tag: [TASK:JUDGE]
        if "[TASK:JUDGE]" in prompt or "[TASK:JUDGE]" in (system_prompt or ""):
            if "[VERDICT:Contradicted]" in prompt:
                verdict = "Contradicted"
                conf = 0.85
                explanation = "Mock judge: Evidence directly contradicts the statement."
            elif "[VERDICT:Unverifiable]" in prompt:
                verdict = "Unverifiable"
                conf = 0.70
                explanation = "Mock judge: Not enough evidence to verify."
            else:
                verdict = "Supported"
                conf = 0.90
                explanation = "Mock judge: Evidence supports the statement."

            return json.dumps({
                "verdict": verdict,
                "confidence": conf,
                "explanation": explanation,
            })

        return self.default_response

    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        self.call_history.append(
            {
                "prompt": prompt,
                "n": n,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "action": "generate_samples",
            }
        )

        self.last_token_usage = {
            "prompt_tokens": max(1, len(prompt.split()) * 2),
            "completion_tokens": max(1, n * 20),
        }

        if self.simulate_error is not None:
            raise self.simulate_error

        # If a canned response matches the prompt for samples, parse or replicate it
        for key, value in self.canned_responses.items():
            if key in prompt:
                try:
                    parsed = json.loads(value)
                    if isinstance(parsed, list):
                        return parsed
                except Exception:
                    pass
                return [value] * n

        samples: List[str] = []
        for i in range(n):
            samples.append(f"Mock sampled answer variation {i + 1} for prompt: {prompt[:40]}...")
        return samples
