"""Anthropic Claude LLM provider implementation with retry and rate-limiting."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from src.llm.base import BaseLLMProvider
from src.utils.rate_limiter import with_retry


class AnthropicProvider(BaseLLMProvider):
    """LLM provider backed by Anthropic API."""

    provider_name: str = "Anthropic"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Anthropic API key must be provided via constructor or ANTHROPIC_API_KEY environment variable."
            )
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
        self._client = client
        self._thread_local = threading.local()
        self.last_token_usage = None

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from anthropic import Anthropic
                self._client = Anthropic(api_key=self.api_key)
            except ImportError as e:
                raise ImportError(
                    "The 'anthropic' package is required to use AnthropicProvider. "
                    "Install it with: pip install anthropic"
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
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self.client.messages.create(**kwargs)
        if hasattr(response, "usage") and response.usage:
            self.last_token_usage = {
                "prompt_tokens": getattr(response.usage, "input_tokens", 0),
                "completion_tokens": getattr(response.usage, "output_tokens", 0),
            }
        else:
            self.last_token_usage = None
        parts = [block.text for block in response.content if hasattr(block, "text")]
        return "".join(parts)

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
