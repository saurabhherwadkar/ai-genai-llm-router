# Config package — handles loading and validating application settings
"""Configuration loading, validation, and access for the LLM Query Router."""

# Re-export the primary config interface for convenient imports
from llm_router.config.loader import ConfigurationError, load_config
from llm_router.config.schema import AppConfig

# Define the public API of this package
__all__ = [
    "AppConfig",
    "ConfigurationError",
    "load_config",
]
