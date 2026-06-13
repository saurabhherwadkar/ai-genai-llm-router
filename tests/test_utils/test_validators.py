# Test validators module — validates input validation and sanitization
"""Unit tests for input validation utility functions."""

from __future__ import annotations  # Enable modern type annotations

import pytest  # Test framework

from llm_router.utils.validators import (
    MAX_QUERY_LENGTH,
    validate_max_tokens,
    validate_query_text,
)


class TestValidateQueryText:
    """Tests for the validate_query_text function."""

    def test_valid_text_passes(self) -> None:
        """Verify normal text passes validation unchanged."""
        # Normal text should be returned after stripping
        result = validate_query_text("Hello, world!")
        assert result == "Hello, world!"

    def test_whitespace_stripped(self) -> None:
        """Verify leading and trailing whitespace is removed."""
        # Whitespace should be stripped from both ends
        result = validate_query_text("  Hello  ")
        assert result == "Hello"

    def test_empty_string_raises_error(self) -> None:
        """Verify empty string raises ValueError."""
        # Empty strings should be rejected
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_query_text("")

    def test_none_like_empty_raises_error(self) -> None:
        """Verify whitespace-only string raises ValueError."""
        # Whitespace-only strings should be rejected
        with pytest.raises(ValueError, match="whitespace only"):
            validate_query_text("   \t\n   ")

    def test_exceeds_max_length_raises_error(self) -> None:
        """Verify text exceeding max length raises ValueError."""
        # Generate text exceeding the maximum length
        long_text = "a" * (MAX_QUERY_LENGTH + 1)
        with pytest.raises(ValueError, match="exceeds maximum length"):
            validate_query_text(long_text)

    def test_exactly_max_length_passes(self) -> None:
        """Verify text at exactly max length passes validation."""
        # Text at exactly the maximum should be accepted
        max_text = "a" * MAX_QUERY_LENGTH
        result = validate_query_text(max_text)
        assert len(result) == MAX_QUERY_LENGTH

    def test_single_character_passes(self) -> None:
        """Verify single character text passes validation."""
        # Single character is above minimum length
        result = validate_query_text("X")
        assert result == "X"


class TestValidateMaxTokens:
    """Tests for the validate_max_tokens function."""

    def test_valid_value_passes(self) -> None:
        """Verify valid max_tokens passes validation."""
        # Value within range should pass
        result = validate_max_tokens(4096, 200000)
        assert result == 4096

    def test_zero_raises_error(self) -> None:
        """Verify zero max_tokens raises ValueError."""
        # Zero is not a valid positive integer
        with pytest.raises(ValueError, match="positive integer"):
            validate_max_tokens(0, 200000)

    def test_negative_raises_error(self) -> None:
        """Verify negative max_tokens raises ValueError."""
        # Negative values are invalid
        with pytest.raises(ValueError, match="positive integer"):
            validate_max_tokens(-100, 200000)

    def test_exceeds_model_max_raises_error(self) -> None:
        """Verify max_tokens exceeding model limit raises ValueError."""
        # Value exceeding model context should be rejected
        with pytest.raises(ValueError, match="exceeds model"):
            validate_max_tokens(300000, 200000)

    def test_at_model_max_passes(self) -> None:
        """Verify max_tokens at exactly model limit passes."""
        # Value at exactly the limit should be accepted
        result = validate_max_tokens(200000, 200000)
        assert result == 200000
