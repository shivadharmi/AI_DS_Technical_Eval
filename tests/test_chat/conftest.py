"""Shared test fixtures for chat assistant tests."""

import pytest
from pathlib import Path

from src.chat.data_store import DataStore

DATA_DIR = Path(__file__).parent.parent.parent / "data"
TELEMETRY_PATH = DATA_DIR / "telemetry_test_data.csv"
REVENUE_PATH = DATA_DIR / "daily_revenue_test_data.csv"


@pytest.fixture
def telemetry_path():
    return TELEMETRY_PATH


@pytest.fixture
def revenue_path():
    return REVENUE_PATH


@pytest.fixture
def mock_llm():
    """FakeListChatModel for testing without API keys."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(responses=["Mock response"])


@pytest.fixture
def data_store():
    """DataStore loaded from real CSV test data."""
    store = DataStore(
        telemetry_path=TELEMETRY_PATH,
        revenue_path=REVENUE_PATH,
    )
    yield store
    store.close()
