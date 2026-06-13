# Client package — Anthropic API client wrapper with error handling
"""Anthropic SDK wrapper providing typed errors and structured logging."""

# Re-export the primary client interface and error types
from llm_router.client.anthropic_client import (
    AnthropicClientWrapper,
    ClientAPIError,
    ClientAuthenticationError,
    ClientNetworkError,
    ClientRateLimitError,
)

# Define the public API of this package
__all__ = [
    "AnthropicClientWrapper",
    "ClientAPIError",
    "ClientAuthenticationError",
    "ClientNetworkError",
    "ClientRateLimitError",
]
