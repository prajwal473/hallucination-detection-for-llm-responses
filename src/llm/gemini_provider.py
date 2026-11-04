"""Google Gemini LLM provider implementation with retry, rate-limiting, and RPM throttling."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from src.llm.base import BaseLLMProvider
from src.utils.rate_limiter import RequestThrottler, with_retry


class GeminiProvider(BaseLLMProvider):
    """LLM provider backed by Google Gemini API via the google-genai SDK."""

    provider_name: str = "Gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
        max_requests_per_minute: Optional[int] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable or api_key argument must be set. "
                "Please set GEMINI_API_KEY to your Google AI Studio API key."
            )

        self.model = model or os.getenv("GEMINI_MODEL")
        if not self.model:
            raise ValueError(
                "GEMINI_MODEL environment variable or model argument must be set (e.g. 'gemini-2.5-flash'). "
                "No default model is assumed. Please set GEMINI_MODEL."
            )

        self._client = client
        self._thread_local = threading.local()
        self.last_token_usage = None
        self.throttler = RequestThrottler(max_requests_per_minute)

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
            except ImportError as e:
                raise ImportError(
                    "The 'google-genai' package is required to use GeminiProvider. "
                    "Install it with: pip install google-genai"
                ) from e
        return self._client

    @client.setter
    def client(self, value: Any) -> None:
        self._client = value

    @with_retry(max_retries=3, initial_delay=1.0, backoff_factor=2.0)
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        self.throttler.acquire()

        config_kwargs: Dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt

        try:
            from google.genai import types
            config = types.GenerateContentConfig(**config_kwargs)
        except Exception:
            config = config_kwargs

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            p_tokens = getattr(usage, "prompt_token_count", None)
            if p_tokens is None and isinstance(usage, dict):
                p_tokens = usage.get("prompt_token_count")
            c_tokens = getattr(usage, "candidates_token_count", None)
            if c_tokens is None and isinstance(usage, dict):
                c_tokens = usage.get("candidates_token_count")

            if p_tokens is not None or c_tokens is not None:
                self.last_token_usage = {
                    "prompt_tokens": int(p_tokens or 0),
                    "completion_tokens": int(c_tokens or 0),
                }
            else:
                self.last_token_usage = None
        else:
            self.last_token_usage = None

        text = getattr(response, "text", None)
        if text is None:
            candidates = getattr(response, "candidates", None)
            if candidates and len(candidates) > 0:
                content = getattr(candidates[0], "content", None)
                parts = getattr(content, "parts", None) if content else None
                if parts:
                    text = "".join(getattr(p, "text", "") for p in parts)

        return text or ""

    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        samples: List[str] = []
        tot_prompt = 0
        tot_completion = 0
        has_usage = False

        for _ in range(n):
            out = self.generate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            samples.append(out)
            u = self.last_token_usage
            if isinstance(u, dict):
                has_usage = True
                tot_prompt += int(u.get("prompt_tokens", 0))
                tot_completion += int(u.get("completion_tokens", 0))

        if has_usage:
            self.last_token_usage = {
                "prompt_tokens": tot_prompt,
                "completion_tokens": tot_completion,
            }
        else:
            self.last_token_usage = None

        return samples
