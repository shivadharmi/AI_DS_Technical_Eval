"""LLM provider factory for LangChain chat models.

Provides a `create_llm()` factory that returns LangChain `BaseChatModel`
instances for OpenAI, Anthropic, or a fake (testing) backend.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel


def create_llm(
    provider: str = "openai",
    model: str | None = None,
    temperature: float = 0.0,
    fake_responses: list[str] | None = None,
) -> BaseChatModel:
    """Create a LangChain chat model for the given provider.

    Args:
        provider: One of "openai", "anthropic", or "fake".
        model: Model name override. Defaults depend on provider.
        temperature: Sampling temperature (0.0 = deterministic).
        fake_responses: Pre-canned responses for the "fake" provider.

    Returns:
        A LangChain BaseChatModel instance.
    """
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model or "claude-haiku-4-20250414", temperature=temperature)
    elif provider == "fake":
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        return FakeListChatModel(responses=fake_responses or [])
    else:
        raise ValueError(f"Unknown provider: {provider}")
