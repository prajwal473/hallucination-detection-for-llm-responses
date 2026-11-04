"""OpenAI LLM provider implementation with retry and rate-limiting."""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional

from src.llm.base import BaseLLMProvider
from src.utils.rate_limiter import with_retry


class OpenAIProvider(BaseLLMProvider):
    """LLM provider backed by OpenAI API."""

    provider_name: str = "OpenAI"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key must be provided via constructor or OPENAI_API_KEY environment variable."
            )
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.base_url = base_url
        self._client = client
        self._thread_local = threading.local()
        self.last_token_usage = None

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            except ImportError as e:
                raise ImportError(
                    "The 'openai' package is required to use OpenAIProvider. "
                    "Install it with: pip install openai"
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
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if hasattr(response, "usage") and response.usage:
            self.last_token_usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
        else:
            self.last_token_usage = None
        content = response.choices[0].message.content
        return content or ""

    @with_retry(max_retries=3, initial_delay=1.0, backoff_factor=2.0)
    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            n=n,
        )
        if hasattr(response, "usage") and response.usage:
            self.last_token_usage = {
                "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
                "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            }
        else:
            self.last_token_usage = None
        return [choice.message.content or "" for choice in response.choices]
