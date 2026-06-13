# Conftest module — shared test fixtures used across all test modules
"""Shared pytest fixtures for the LLM Query Router test suite."""

from __future__ import annotations  # Enable modern type annotations

from pathlib import Path  # Cross-platform path handling

import pytest  # Test framework

from llm_router.config.loader import load_config  # Configuration loading
from llm_router.config.schema import AppConfig  # Configuration model
from llm_router.models.data_models import ModelTier, Query  # Data models
from llm_router.utils.logging import reset_logging  # Logging reset utility


@pytest.fixture
def config_path() -> Path:
    """Return the path to the test configuration file.

    Returns:
        Path to the project's default settings.yaml configuration.
    """
    # Use the project's actual config file for integration-style tests
    return Path("config/settings.yaml")


@pytest.fixture
def sample_config(config_path: Path) -> AppConfig:
    """Load and return the default application configuration for testing.

    Returns:
        Validated AppConfig instance from the default settings file.
    """
    # Load the real configuration to test with actual settings
    return load_config(config_path)


@pytest.fixture
def simple_query() -> Query:
    """Create a simple factual query that should route to Haiku.

    Returns:
        Query instance with a basic factual question.
    """
    # Simple factual questions require minimal reasoning capability
    return Query(text="What is the capital of France?")


@pytest.fixture
def medium_query() -> Query:
    """Create a medium complexity query that should route to Sonnet.

    Returns:
        Query instance with a moderately complex analytical question.
    """
    # Analytical comparisons require moderate reasoning capability
    return Query(
        text="Explain the difference between TCP and UDP protocols "
        "and describe when you would use each one in a real-world application."
    )


@pytest.fixture
def complex_query() -> Query:
    """Create a complex query that should route to Opus.

    Returns:
        Query instance with a multi-step reasoning and code question.
    """
    # Multi-step reasoning with code requires the most capable model
    return Query(
        text="Compare and contrast the time complexity of quicksort versus "
        "mergesort, analyze their behavior on partially sorted data with "
        "mathematical proof of the average case, and implement an adaptive "
        "hybrid sorting algorithm in Python that switches between them "
        "based on input characteristics. Step by step, evaluate the "
        "trade-offs of each approach."
    )


@pytest.fixture(autouse=True)
def reset_logging_state() -> None:
    """Reset logging configuration before each test to prevent handler leaks.

    This runs automatically for every test via autouse=True.
    """
    # Reset the logging state to prevent handlers accumulating across tests
    reset_logging()


@pytest.fixture
def test_config_dict() -> dict:
    """Return a minimal valid configuration dictionary for unit testing.

    Returns:
        Dictionary matching the AppConfig schema with test values.
    """
    # Minimal valid config for isolated unit tests (no file dependency)
    return {
        "models": {
            "haiku": {
                "model_id": "claude-haiku-4-5",
                "display_name": "Test Haiku",
                "max_context_tokens": 200000,
                "cost_per_million_input": 1.0,
                "cost_per_million_output": 5.0,
            },
            "sonnet": {
                "model_id": "claude-sonnet-4-6",
                "display_name": "Test Sonnet",
                "max_context_tokens": 1000000,
                "cost_per_million_input": 3.0,
                "cost_per_million_output": 15.0,
            },
            "opus": {
                "model_id": "claude-opus-4-8",
                "display_name": "Test Opus",
                "max_context_tokens": 1000000,
                "cost_per_million_input": 5.0,
                "cost_per_million_output": 25.0,
            },
        },
        "routing": {
            "haiku_max_threshold": 0.3,
            "sonnet_max_threshold": 0.7,
        },
        "analysis": {
            "weights": {
                "length": 0.15,
                "vocabulary": 0.15,
                "domain_keywords": 0.20,
                "question_type": 0.15,
                "code_math_presence": 0.20,
                "multi_step_reasoning": 0.15,
            },
            "length_thresholds": {"short": 50, "medium": 200, "long": 500},
            "domain_keywords": {
                "technical": ["algorithm", "architecture", "implementation"],
                "academic": ["hypothesis", "methodology", "theorem"],
                "code_indicators": ["```", "def ", "class ", "import "],
                "math_indicators": ["equation", "integral", "derivative"],
                "multi_step_indicators": [
                    "step by step",
                    "compare and contrast",
                    "analyze",
                    "evaluate",
                ],
            },
        },
        "client": {
            "max_retries": 3,
            "timeout_seconds": 60.0,
            "max_tokens_default": 4096,
        },
        "logging": {
            "level": "DEBUG",
            "format": "text",
            "include_timestamp": False,
            "log_file": None,
        },
    }
