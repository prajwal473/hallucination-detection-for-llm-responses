"""Factory for creating and resolving LLM providers with lazy imports."""

from __future__ import annotations

import logging
import os
from typing import Optional

from src.llm.base import BaseLLMProvider
from src.llm.mock import MockLLMProvider

logger = logging.getLogger(__name__)


def get_llm_provider(
    provider_name: Optional[str] = None,
    model: Optional[str] = None,
    allow_mock_fallback: bool = True,
    max_requests_per_minute: Optional[int] = None,
) -> BaseLLMProvider:
    """Create an LLM provider based on name or environment setting with lazy loading.

    Args:
        provider_name: 'mock', 'openai', 'anthropic', 'gemini', 'hf_local', or 'default'.
        model: Specific model name to override the provider default.
        allow_mock_fallback: If True, falls back to MockLLMProvider when API keys are missing.
        max_requests_per_minute: Optional requests-per-minute throttle ceiling.

    Returns:
        An instance of BaseLLMProvider.
    """
    selected = (provider_name or os.getenv("DEFAULT_LLM_PROVIDER", "mock")).lower().strip()
    if selected == "default":
        selected = os.getenv("DEFAULT_LLM_PROVIDER", "mock").lower().strip()

    if selected == "mock":
        return MockLLMProvider()

    if selected == "none":
        from src.llm.base import NoneLLMProvider
        return NoneLLMProvider(model=model)

    if selected == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            if allow_mock_fallback:
                logger.warning(
                    "OPENAI_API_KEY not found. Falling back to MockLLMProvider for offline execution."
                )
                return MockLLMProvider()
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI provider.")
        from src.llm.openai_provider import OpenAIProvider
        return OpenAIProvider(api_key=api_key, model=model)

    if selected == "anthropic":
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            if allow_mock_fallback:
                logger.warning(
                    "ANTHROPIC_API_KEY not found. Falling back to MockLLMProvider for offline execution."
                )
                return MockLLMProvider()
            raise ValueError("ANTHROPIC_API_KEY environment variable is required for Anthropic provider.")
        from src.llm.anthropic_provider import AnthropicProvider
        return AnthropicProvider(api_key=api_key, model=model)

    if selected == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            if allow_mock_fallback:
                logger.warning(
                    "GEMINI_API_KEY not found. Falling back to MockLLMProvider for offline execution."
                )
                return MockLLMProvider()
            raise ValueError("GEMINI_API_KEY environment variable is required for Gemini provider.")
        from src.llm.gemini_provider import GeminiProvider
        return GeminiProvider(
            api_key=api_key,
            model=model,
            max_requests_per_minute=max_requests_per_minute,
        )

    if selected == "hf_local":
        from src.llm.hf_local_provider import HFLocalProvider
        return HFLocalProvider(model_name=model)

    logger.warning("Unknown provider '%s'. Defaulting to MockLLMProvider.", selected)
    return MockLLMProvider()
