# Test router module — validates routing logic and cost estimation
"""Unit tests for the QueryRouter class including mocked API interactions."""

from __future__ import annotations  # Enable modern type annotations

from unittest.mock import AsyncMock, patch  # Async mocking utilities

import pytest  # Test framework

from llm_router.client.anthropic_client import ClientRateLimitError  # Error types
from llm_router.config.schema import AppConfig  # Configuration model
from llm_router.models.data_models import (  # Data models
    MessageResult,
    ModelTier,
    Query,
)
from llm_router.router.router import QueryRouter, RouterError  # Router and error


class TestQueryRouterRoute:
    """Tests for the route() method (analysis only, no API call)."""

    def test_simple_query_routes_to_haiku(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify simple queries get routed to Haiku tier."""
        # Simple factual questions should route to the cheapest model
        router = QueryRouter(sample_config)
        decision = router.route(simple_query)
        assert decision.selected_tier == ModelTier.HAIKU
        assert decision.selected_model_id == "claude-haiku-4-5"

    def test_complex_query_routes_above_haiku(
        self, sample_config: AppConfig, complex_query: Query
    ) -> None:
        """Verify complex queries route above the Haiku tier."""
        # Multi-step reasoning queries should not route to cheapest model
        router = QueryRouter(sample_config)
        decision = router.route(complex_query)
        assert decision.selected_tier in (ModelTier.SONNET, ModelTier.OPUS)
        assert decision.selected_model_id in ("claude-sonnet-4-6", "claude-opus-4-8")

    def test_routing_decision_contains_query(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify the routing decision includes the original query."""
        # The decision should reference the original query
        router = QueryRouter(sample_config)
        decision = router.route(simple_query)
        assert decision.query == simple_query

    def test_routing_decision_contains_complexity(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify the routing decision includes complexity analysis."""
        # The decision should include full complexity analysis
        router = QueryRouter(sample_config)
        decision = router.route(simple_query)
        assert decision.complexity is not None
        assert decision.complexity.overall_score >= 0.0


class TestQueryRouterRouteAndExecute:
    """Tests for the route_and_execute() method (with mocked API)."""

    @pytest.mark.asyncio
    async def test_successful_execution(self, sample_config: AppConfig) -> None:
        """Verify successful end-to-end query execution."""
        # Mock the API client to return a canned response
        mock_result = MessageResult(
            text="Paris is the capital of France.",
            model_id="claude-haiku-4-5",
            input_tokens=15,
            output_tokens=8,
        )

        router = QueryRouter(sample_config)
        # Patch the client's send_message method
        router._client.send_message = AsyncMock(return_value=mock_result)

        # Execute with a simple query
        query = Query(text="What is the capital of France?")
        response = await router.route_and_execute(query)

        # Verify the response structure
        assert response.text == "Paris is the capital of France."
        assert response.model_id == "claude-haiku-4-5"
        assert response.input_tokens == 15
        assert response.output_tokens == 8
        assert response.estimated_cost > 0

    @pytest.mark.asyncio
    async def test_api_error_raises_router_error(
        self, sample_config: AppConfig
    ) -> None:
        """Verify API errors are wrapped in RouterError."""
        # Mock the API client to raise a rate limit error
        router = QueryRouter(sample_config)
        router._client.send_message = AsyncMock(
            side_effect=ClientRateLimitError("Rate limit exceeded")
        )

        # Execute should raise RouterError wrapping the client error
        query = Query(text="What is the capital of France?")
        with pytest.raises(RouterError, match="Failed to execute"):
            await router.route_and_execute(query)

    @pytest.mark.asyncio
    async def test_system_prompt_passed_to_client(
        self, sample_config: AppConfig
    ) -> None:
        """Verify system prompt is forwarded to the API client."""
        # Mock the API client
        mock_result = MessageResult(
            text="Response",
            model_id="claude-haiku-4-5",
            input_tokens=10,
            output_tokens=5,
        )
        router = QueryRouter(sample_config)
        router._client.send_message = AsyncMock(return_value=mock_result)

        # Execute with a system prompt
        query = Query(text="Hello")
        await router.route_and_execute(query, system_prompt="You are helpful.")

        # Verify system prompt was passed through
        call_kwargs = router._client.send_message.call_args
        assert call_kwargs.kwargs.get("system_prompt") == "You are helpful."


class TestCostEstimation:
    """Tests for cost estimation logic."""

    def test_haiku_cost_calculation(self, sample_config: AppConfig) -> None:
        """Verify Haiku cost uses correct pricing ($1/$5 per million)."""
        # Calculate expected cost for known token counts
        router = QueryRouter(sample_config)
        cost = router._estimate_cost(
            tier=ModelTier.HAIKU,
            input_tokens=1000,
            output_tokens=500,
        )
        # Haiku: 1000/1M * $1 + 500/1M * $5 = $0.001 + $0.0025 = $0.0035
        expected = (1000 / 1_000_000) * 1.0 + (500 / 1_000_000) * 5.0
        assert abs(cost - expected) < 1e-10

    def test_opus_cost_calculation(self, sample_config: AppConfig) -> None:
        """Verify Opus cost uses correct pricing ($5/$25 per million)."""
        # Calculate expected cost for known token counts
        router = QueryRouter(sample_config)
        cost = router._estimate_cost(
            tier=ModelTier.OPUS,
            input_tokens=2000,
            output_tokens=1000,
        )
        # Opus: 2000/1M * $5 + 1000/1M * $25 = $0.01 + $0.025 = $0.035
        expected = (2000 / 1_000_000) * 5.0 + (1000 / 1_000_000) * 25.0
        assert abs(cost - expected) < 1e-10

    def test_zero_tokens_zero_cost(self, sample_config: AppConfig) -> None:
        """Verify zero tokens results in zero cost."""
        # Edge case: no tokens consumed
        router = QueryRouter(sample_config)
        cost = router._estimate_cost(
            tier=ModelTier.SONNET,
            input_tokens=0,
            output_tokens=0,
        )
        assert cost == 0.0
