# Validators module — input validation and sanitization utilities
"""Input validation utilities for query text and API parameters."""

from __future__ import annotations  # Enable modern type annotations

# Maximum allowed query length in characters (prevents memory abuse)
MAX_QUERY_LENGTH = 100_000

# Minimum meaningful query length in characters
MIN_QUERY_LENGTH = 1


def validate_query_text(text: str) -> str:
    """Validate and sanitize incoming query text.

    Performs the following checks:
    1. Text is not None or empty
    2. Text is not whitespace-only
    3. Text does not exceed maximum length
    4. Text is stripped of leading/trailing whitespace

    Args:
        text: Raw input text from the user.

    Returns:
        Sanitized text with leading/trailing whitespace removed.

    Raises:
        ValueError: If text is empty, whitespace-only, or exceeds max length.
    """
    # Check for None or empty string input
    if not text:
        raise ValueError("Query text cannot be empty")

    # Strip leading and trailing whitespace for normalization
    stripped = text.strip()

    # Check if text was only whitespace after stripping
    if len(stripped) < MIN_QUERY_LENGTH:
        raise ValueError("Query text cannot be whitespace only")

    # Enforce maximum length to prevent memory exhaustion attacks
    if len(stripped) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query text exceeds maximum length of {MAX_QUERY_LENGTH} characters "
            f"(received {len(stripped)} characters)"
        )

    # Return the sanitized text
    return stripped


def validate_max_tokens(max_tokens: int, model_max_context: int) -> int:
    """Validate that max_tokens is within acceptable range for the model.

    Args:
        max_tokens: Requested maximum tokens for the response.
        model_max_context: Maximum context window size for the target model.

    Returns:
        The validated max_tokens value.

    Raises:
        ValueError: If max_tokens is non-positive or exceeds model limits.
    """
    # Ensure max_tokens is a positive integer
    if max_tokens <= 0:
        raise ValueError(
            f"max_tokens must be a positive integer, got {max_tokens}"
        )

    # Ensure max_tokens does not exceed the model's context window
    if max_tokens > model_max_context:
        raise ValueError(
            f"max_tokens ({max_tokens}) exceeds model's maximum "
            f"context window ({model_max_context})"
        )

    # Return the validated value unchanged
    return max_tokens
