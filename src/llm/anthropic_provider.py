"""Anthropic Claude LLM provider implementation with retry and rate-limiting."""

from __future__ import annotations

import os
from typing import List, Optional
from anthropic import Anthropic

from src.llm.base import BaseLLMProvider
from src.utils.rate_limiter import with_retry


class AnthropicProvider(BaseLLMProvider):
    """LLM provider backed by Anthropic API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Anthropic API key must be provided via constructor or ANTHROPIC_API_KEY environment variable."
            )
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
        self.client = Anthropic(api_key=self.api_key)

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
        for _ in range(n):
            out = self.generate(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            samples.append(out)
        return samples
