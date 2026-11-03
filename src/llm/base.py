"""Abstract base interface for LLM providers."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class BaseLLMProvider(ABC):
    """Abstract interface defining the contract for all LLM providers."""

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
