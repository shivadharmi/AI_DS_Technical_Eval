"""Tests for the create_llm() factory."""

import pytest

from langchain_core.language_models import BaseChatModel
from src.chat.llm_provider import create_llm


class TestCreateLLM:
    def test_fake_provider(self):
        llm = create_llm(provider="fake", fake_responses=["hello"])
        assert isinstance(llm, BaseChatModel)

    def test_openai_provider(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        llm = create_llm(provider="openai")
        assert isinstance(llm, BaseChatModel)

    def test_anthropic_provider(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
        llm = create_llm(provider="anthropic")
        assert isinstance(llm, BaseChatModel)

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError):
            create_llm(provider="invalid")

    def test_custom_model(self):
        llm = create_llm(provider="fake", fake_responses=["test"])
        assert llm is not None

    def test_fake_provider_returns_response(self):
        llm = create_llm(provider="fake", fake_responses=["hello world"])
        result = llm.invoke("test")
        assert "hello world" in result.content
