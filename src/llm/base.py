"""Abstract base interface for LLM providers."""

from __future__ import annotations

import json
import re
import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ProviderError(Exception):
    """Raised when an LLM provider encounters a permanent, non-retryable error."""
    pass


class BaseLLMProvider(ABC):
    """Abstract interface defining the contract for all LLM providers."""

    @property
    def last_token_usage(self) -> Optional[Dict[str, int]]:
        """Return token usage for the last call in the current thread: {'prompt_tokens': int, 'completion_tokens': int} or None."""
        if hasattr(self, "_thread_local"):
            return getattr(self._thread_local, "last_token_usage", None)
        return getattr(self, "_last_token_usage", None)

    @last_token_usage.setter
    def last_token_usage(self, usage: Optional[Dict[str, int]]) -> None:
        if not hasattr(self, "_thread_local"):
            self._thread_local = threading.local()
        self._thread_local.last_token_usage = usage

    def get_last_token_usage(self) -> Optional[Dict[str, int]]:
        """Return thread-local token usage for the last call, or None if unmeasured."""
        return self.last_token_usage

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        """Generate a raw text completion for a given prompt."""
        pass

    @abstractmethod
    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        """Generate n stochastic text completions for self-consistency evaluation."""
        pass

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> T:
        """Generate structured data conforming to a Pydantic model.

        Default implementation asks the LLM for valid JSON and parses it.
        Provider subclasses may override this if they have native structured output APIs.
        """
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        augmented_system = (
            (system_prompt + "\n\n" if system_prompt else "")
            + "You must respond ONLY with a valid JSON object matching this JSON Schema:\n"
            + schema_json
            + "\nDo NOT include markdown formatting, backticks, or preamble. Return raw JSON only."
        )

        raw_output = self.generate(
            prompt=prompt,
            system_prompt=augmented_system,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return self.parse_json_to_model(raw_output, response_model)

    @staticmethod
    def parse_json_to_model(text: str, response_model: Type[T]) -> T:
        """Utility to clean and parse JSON from LLM text into a Pydantic model."""
        cleaned = text.strip()
        # Remove markdown code fences if present (e.g. ```json ... ```)
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\n?", "", cleaned)
            cleaned = re.sub(r"\n?```$", "", cleaned)
            cleaned = cleaned.strip()

        # Find first '{' or '[' and last '}' or ']'
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1)

        data = json.loads(cleaned)
        return response_model.model_validate(data)


class NoneLLMProvider(BaseLLMProvider):
    """Null LLM provider for NLI-only evaluation without LLM calls."""

    provider_name: str = "none"

    def __init__(self, model: Optional[str] = "none") -> None:
        self.model = model or "none"
        self._thread_local = threading.local()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> str:
        raise RuntimeError("No LLM calls allowed when provider is 'none' (NLI-only, no LLM).")

    def generate_samples(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 300,
    ) -> List[str]:
        raise RuntimeError("No LLM calls allowed when provider is 'none' (NLI-only, no LLM).")

