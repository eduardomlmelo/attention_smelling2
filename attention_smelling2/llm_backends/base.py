"""
Base class for LLM backends.
"""

from abc import ABC, abstractmethod


class LLMBackend(ABC):
    """
    Abstract base class for LLM backends.
    Stores configuration for different LLM service types.
    """
    @abstractmethod
    def get_type(self) -> str:
        """Return the type of LLM backend (e.g., 'openai', 'local')"""
        pass
