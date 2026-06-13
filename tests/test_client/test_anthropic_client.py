# Test Anthropic client — validates error mapping and response handling
"""Unit tests for the Anthropic client wrapper with mocked SDK interactions."""

from __future__ import annotations  # Enable modern type annotations

from unittest.mock import AsyncMock, MagicMock, patch  # Mocking utilities

import pytest  # Test framework

from llm_router.client.anthropic_client import (
    AnthropicClientWrapper,
    ClientAPIError,
    ClientAuthenticationError,
    ClientNetworkError,
    ClientRateLimitError,
)
from llm_router.config.schema import AppConfig  # Configuration model


class TestAnthropicClientWrapper:
    """Tests for the AnthropicClientWrapper class."""

    @pytest.mark.asyncio
    async def test_successful_message_send(self, sample_config: AppConfig) -> None:
        """Verify successful API call returns MessageResult."""
        # Create wrapper and mock the underlying SDK client
        wrapper = AnthropicClientWrapper(sample_config)

        # Create a mock response object matching Anthropic SDK structure
        mock_text_block = MagicMock()
        mock_text_block.type = "text"
        mock_text_block.text = "Response text"

        mock_usage = MagicMock()
        mock_usage.input_tokens = 100
        mock_usage.output_tokens = 50

        mock_response = MagicMock()
        mock_response.content = [mock_text_block]
        mock_response.usage = mock_usage

        # Patch the SDK client's messages.create method
        wrapper._client.messages.create = AsyncMock(return_value=mock_response)

        # Execute the send_message call
        result = await wrapper.send_message(
            query_text="Test query",
            model_id="claude-haiku-4-5",
        )

        # Verify the result structure
        assert result.text == "Response text"
        assert result.model_id == "claude-haiku-4-5"
        assert result.input_tokens == 100
        assert result.output_tokens == 50

    @pytest.mark.asyncio
    async def test_authentication_error_mapped(
        self, sample_config: AppConfig
    ) -> None:
        """Verify SDK AuthenticationError maps to ClientAuthenticationError."""
        import anthropic

        # Create wrapper and mock SDK to raise auth error
        wrapper = AnthropicClientWrapper(sample_config)

        # Create a mock AuthenticationError
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.json.return_value = {"error": {"message": "Invalid API key"}}

        auth_error = anthropic.AuthenticationError(
            message="Invalid API key",
            response=mock_response,
            body={"error": {"message": "Invalid API key"}},
        )
        wrapper._client.messages.create = AsyncMock(side_effect=auth_error)

        # Should raise our domain-specific exception
        with pytest.raises(ClientAuthenticationError, match="Invalid API key"):
            await wrapper.send_message(
                query_text="Test",
                model_id="claude-haiku-4-5",
            )

    @pytest.mark.asyncio
    async def test_rate_limit_error_mapped(self, sample_config: AppConfig) -> None:
        """Verify SDK RateLimitError maps to ClientRateLimitError."""
        import anthropic

        # Create wrapper and mock SDK to raise rate limit error
        wrapper = AnthropicClientWrapper(sample_config)

        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.json.return_value = {"error": {"message": "Rate limited"}}

        rate_error = anthropic.RateLimitError(
            message="Rate limited",
            response=mock_response,
            body={"error": {"message": "Rate limited"}},
        )
        wrapper._client.messages.create = AsyncMock(side_effect=rate_error)

        # Should raise our domain-specific exception
        with pytest.raises(ClientRateLimitError, match="Rate limit"):
            await wrapper.send_message(
                query_text="Test",
                model_id="claude-haiku-4-5",
            )

    @pytest.mark.asyncio
    async def test_connection_error_mapped(self, sample_config: AppConfig) -> None:
        """Verify SDK APIConnectionError maps to ClientNetworkError."""
        import anthropic

        # Create wrapper and mock SDK to raise connection error
        wrapper = AnthropicClientWrapper(sample_config)

        conn_error = anthropic.APIConnectionError(request=MagicMock())
        wrapper._client.messages.create = AsyncMock(side_effect=conn_error)

        # Should raise our domain-specific exception
        with pytest.raises(ClientNetworkError, match="connect"):
            await wrapper.send_message(
                query_text="Test",
                model_id="claude-haiku-4-5",
            )

    @pytest.mark.asyncio
    async def test_generic_api_error_mapped(self, sample_config: AppConfig) -> None:
        """Verify SDK APIStatusError maps to ClientAPIError."""
        import anthropic

        # Create wrapper and mock SDK to raise a 500 error
        wrapper = AnthropicClientWrapper(sample_config)

        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.json.return_value = {"error": {"message": "Server error"}}

        api_error = anthropic.InternalServerError(
            message="Server error",
            response=mock_response,
            body={"error": {"message": "Server error"}},
        )
        wrapper._client.messages.create = AsyncMock(side_effect=api_error)

        # Should raise our generic API error
        with pytest.raises(ClientAPIError, match="500"):
            await wrapper.send_message(
                query_text="Test",
                model_id="claude-haiku-4-5",
            )

    @pytest.mark.asyncio
    async def test_default_max_tokens_used(self, sample_config: AppConfig) -> None:
        """Verify config default max_tokens is used when not specified."""
        # Create wrapper and mock the SDK client
        wrapper = AnthropicClientWrapper(sample_config)

        mock_text_block = MagicMock()
        mock_text_block.type = "text"
        mock_text_block.text = "Response"
        mock_usage = MagicMock()
        mock_usage.input_tokens = 10
        mock_usage.output_tokens = 5
        mock_response = MagicMock()
        mock_response.content = [mock_text_block]
        mock_response.usage = mock_usage

        wrapper._client.messages.create = AsyncMock(return_value=mock_response)

        # Call without specifying max_tokens
        await wrapper.send_message(
            query_text="Test",
            model_id="claude-haiku-4-5",
        )

        # Verify the default was used in the API call
        call_kwargs = wrapper._client.messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == sample_config.client.max_tokens_default

    @pytest.mark.asyncio
    async def test_system_prompt_included_when_provided(
        self, sample_config: AppConfig
    ) -> None:
        """Verify system prompt is included in API call when provided."""
        # Create wrapper and mock the SDK client
        wrapper = AnthropicClientWrapper(sample_config)

        mock_text_block = MagicMock()
        mock_text_block.type = "text"
        mock_text_block.text = "Response"
        mock_usage = MagicMock()
        mock_usage.input_tokens = 10
        mock_usage.output_tokens = 5
        mock_response = MagicMock()
        mock_response.content = [mock_text_block]
        mock_response.usage = mock_usage

        wrapper._client.messages.create = AsyncMock(return_value=mock_response)

        # Call with a system prompt
        await wrapper.send_message(
            query_text="Test",
            model_id="claude-haiku-4-5",
            system_prompt="Be helpful",
        )

        # Verify system prompt was included in the call
        call_kwargs = wrapper._client.messages.create.call_args.kwargs
        assert call_kwargs["system"] == "Be helpful"
