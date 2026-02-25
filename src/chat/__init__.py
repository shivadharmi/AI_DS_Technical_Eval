"""Chat-based analytics assistant for EV fleet data.

Public API:
    ChatAssistant - Main orchestrator (use .ask() to query)
    DataStore - Database abstraction layer
    create_llm - Factory for LangChain chat models
"""

from .assistant import ChatAssistant
from .data_store import DataStore
from .llm_provider import create_llm

__all__ = [
    "ChatAssistant",
    "DataStore",
    "create_llm",
]
