# Anthropic client module — wraps the SDK with structured error handling
"""Anthropic API client wrapper with typed exceptions and structured logging.

Wraps the official Anthropic Python SDK to provide:
- Domain-specific exception types for each failure mode
- Structured logging of all API interactions
- Configurable timeouts and retry behavior
- Clean resource management via async context manager support
"""

from __future__ import annotations  # Enable modern type annotations

import anthropic  # Official Anthropic Python SDK

from llm_router.config.schema import AppConfig  # Application configuration
from llm_router.models.data_models import MessageResult  # Return type
from llm_router.utils.logging import get_logger  # Module-scoped logger

# Module-level logger for API client diagnostics
logger = get_logger("client.anthropic")


class ClientAuthenticationError(Exception):
    """Raised when the API key is invalid or missing.

    This indicates a configuration problem that cannot be resolved by retrying.
    The user must provide a valid ANTHROPIC_API_KEY environment variable.
    """

    pass


class ClientRateLimitError(Exception):
    """Raised when the API rate limit has been exceeded.

    This is a transient error — the SDK will retry automatically based on
    the configured max_retries setting. This exception surfaces only after
    all retries have been exhausted.
    """

    pass


class ClientNetworkError(Exception):
    """Raised when a network connectivity issue prevents the API call.

    This covers DNS resolution failures, connection timeouts, TLS errors,
    and other transport-layer problems.
    """

    pass


class ClientAPIError(Exception):
    """Raised for all other API errors not covered by specific exception types.

    Includes server errors (5xx), bad request errors (400), and any other
    unexpected error responses from the Anthropic API.
    """

    pass


class AnthropicClientWrapper:
    """Wraps the Anthropic Python SDK with error handling and logging.

    Provides a simplified interface for sending messages to Claude models
    with automatic retry, timeout management, and structured error reporting.

    The API key is resolved from the ANTHROPIC_API_KEY environment variable
    by the SDK — it is never stored in code or configuration files.

    Attributes:
        _config: Application configuration for client behavior.
        _client: The underlying AsyncAnthropic SDK client instance.
    """

    def __init__(self, config: AppConfig) -> None:
        """Initialize the client wrapper with application configuration.

        Creates the underlying AsyncAnthropic client with configured
        retry count and timeout settings.

        Args:
            config: Application configuration containing client settings.
        """
        # Store config reference for max_tokens default access
        self._config = config
        # Initialize the async SDK client with configured behavior
        self._client = anthropic.AsyncAnthropic(
            max_retries=config.client.max_retries,
            timeout=config.client.timeout_seconds,
        )
        # Log successful client initialization
        logger.info(
            "Anthropic client initialized (max_retries=%d, timeout=%.1fs)",
            config.client.max_retries,
            config.client.timeout_seconds,
        )

    async def send_message(
        self,
        query_text: str,
        model_id: str,
        max_tokens: int | None = None,
        system_prompt: str | None = None,
    ) -> MessageResult:
        """Send a message to the Claude API and return the response.

        Constructs the API request, sends it via the SDK, and maps any
        errors to domain-specific exception types for clean error handling
        by callers.

        Args:
            query_text: The user's query text to send to Claude.
            model_id: The Claude model ID to route the request to.
            max_tokens: Maximum tokens in response (uses config default if None).
            system_prompt: Optional system prompt to prepend to the conversation.

        Returns:
            MessageResult containing the response text and token usage.

        Raises:
            ClientAuthenticationError: API key is invalid or missing.
            ClientRateLimitError: Rate limit exceeded after all retries.
            ClientNetworkError: Network connectivity issue.
            ClientAPIError: Any other API error.
        """
        # Use configured default if max_tokens not specified
        effective_max_tokens = max_tokens or self._config.client.max_tokens_default

        # Log the outgoing request at debug level (no sensitive data)
        logger.debug(
            "Sending message to model=%s, max_tokens=%d, query_length=%d",
            model_id,
            effective_max_tokens,
            len(query_text),
        )

        try:
            # Build the request keyword arguments
            request_kwargs: dict = {
                "model": model_id,
                "max_tokens": effective_max_tokens,
                "messages": [{"role": "user", "content": query_text}],
            }

            # Add system prompt if provided
            if system_prompt:
                request_kwargs["system"] = system_prompt

            # Send the message via the async SDK client
            response = await self._client.messages.create(**request_kwargs)

        except anthropic.AuthenticationError as err:
            # Map SDK authentication error to our domain exception
            logger.error("Authentication failed: %s", err.message)
            raise ClientAuthenticationError(
                f"Invalid API key or authentication failure: {err.message}"
            ) from err

        except anthropic.RateLimitError as err:
            # Map SDK rate limit error (after all retries exhausted)
            logger.warning("Rate limit exceeded after retries: %s", err.message)
            raise ClientRateLimitError(
                f"API rate limit exceeded: {err.message}"
            ) from err

        except anthropic.APIConnectionError as err:
            # Map SDK connection error to network exception
            logger.error("Network error connecting to API: %s", str(err))
            raise ClientNetworkError(
                f"Failed to connect to Anthropic API: {str(err)}"
            ) from err

        except anthropic.APIStatusError as err:
            # Map all other status errors to generic API exception
            logger.error(
                "API error (status=%d): %s", err.status_code, err.message
            )
            raise ClientAPIError(
                f"API error (HTTP {err.status_code}): {err.message}"
            ) from err

        # Extract the text response from the first text content block
        response_text = ""
        for block in response.content:
            if block.type == "text":
                response_text = block.text
                break

        # Log successful response with token usage
        logger.info(
            "Response received from %s: input_tokens=%d, output_tokens=%d",
            model_id,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )

        # Return the structured result with usage metadata
        return MessageResult(
            text=response_text,
            model_id=model_id,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client and release resources.

        Should be called when the client is no longer needed to prevent
        resource leaks from open HTTP connections.
        """
        # Close the async HTTP client to release connection pool
        await self._client.close()
        # Log the client shutdown
        logger.info("Anthropic client closed")
