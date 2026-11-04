"""LLM Provider abstractions and factory with lazy loading."""

from typing import TYPE_CHECKING

from src.llm.base import BaseLLMProvider, ProviderError
from src.llm.factory import get_llm_provider
from src.llm.mock import MockLLMProvider

if TYPE_CHECKING:
    from src.llm.anthropic_provider import AnthropicProvider
    from src.llm.hf_local_provider import HFLocalProvider
    from src.llm.openai_provider import OpenAIProvider

__all__ = [
    "BaseLLMProvider",
    "ProviderError",
    "MockLLMProvider",
    "get_llm_provider",
    "OpenAIProvider",
    "AnthropicProvider",
    "HFLocalProvider",
]


def __getattr__(name: str):
    if name == "OpenAIProvider":
        from src.llm.openai_provider import OpenAIProvider
        return OpenAIProvider
    if name == "AnthropicProvider":
        from src.llm.anthropic_provider import AnthropicProvider
        return AnthropicProvider
    if name == "HFLocalProvider":
        from src.llm.hf_local_provider import HFLocalProvider
        return HFLocalProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
