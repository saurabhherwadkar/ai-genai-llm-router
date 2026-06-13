# Router module — coordinates complexity analysis with API dispatch
"""Query router that analyzes complexity and dispatches to the appropriate model.

This module is the primary orchestrator of the LLM Query Router. It:
1. Receives a user query
2. Delegates complexity analysis to the ComplexityAnalyzer
3. Maps the recommended tier to a concrete model ID
4. Optionally dispatches the query to the Anthropic API
5. Returns structured results with cost estimation
"""

from __future__ import annotations  # Enable modern type annotations

from llm_router.analyzer.complexity import ComplexityAnalyzer  # Analysis engine
from llm_router.client.anthropic_client import (  # API client and errors
    AnthropicClientWrapper,
    ClientAPIError,
    ClientAuthenticationError,
    ClientNetworkError,
    ClientRateLimitError,
)
from llm_router.config.schema import AppConfig  # Application configuration
from llm_router.models.data_models import (  # Data models
    ModelTier,
    Query,
    RoutingDecision,
    RouterResponse,
)
from llm_router.utils.logging import get_logger  # Module-scoped logger

# Module-level logger for routing diagnostics
logger = get_logger("router")


class RouterError(Exception):
    """Raised when routing or execution fails after all recovery attempts.

    Wraps underlying client errors to provide a unified error interface
    for consumers of the QueryRouter.
    """

    pass


class QueryRouter:
    """Routes queries to the appropriate Claude model based on complexity.

    Orchestrates the full routing pipeline:
    - Complexity analysis via weighted signal extraction
    - Tier selection based on configured thresholds
    - Optional API dispatch with error handling
    - Cost estimation based on token usage

    Attributes:
        _config: Application configuration for model IDs and thresholds.
        _analyzer: ComplexityAnalyzer instance for scoring queries.
        _client: AnthropicClientWrapper instance for API calls.
    """

    def __init__(self, config: AppConfig) -> None:
        """Initialize the router with all required dependencies.

        Args:
            config: Complete application configuration containing model
                definitions, routing thresholds, and client settings.
        """
        # Store configuration for model ID and cost lookups
        self._config = config
        # Initialize the complexity analyzer with full config
        self._analyzer = ComplexityAnalyzer(config)
        # Initialize the API client wrapper with client settings
        self._client = AnthropicClientWrapper(config)
        # Log successful router initialization
        logger.info("QueryRouter initialized successfully")

    def route(self, query: Query) -> RoutingDecision:
        """Analyze query complexity and determine routing without API call.

        This method performs only the analysis and routing decision — it does
        NOT send the query to the Anthropic API. Use this for dry-run testing
        or when you want to inspect the routing decision before execution.

        Args:
            query: The user query to analyze and route.

        Returns:
            RoutingDecision containing the complexity analysis, selected
            model ID, and selected tier.
        """
        # Run complexity analysis across all signal dimensions
        complexity = self._analyzer.analyze(query)

        # Look up the concrete model ID for the recommended tier
        model_id = self._get_model_id(complexity.recommended_tier)

        # Log the routing decision
        logger.info(
            "Routing decision: query='%s...' -> tier=%s, model=%s (score=%.3f)",
            query.text[:40],
            complexity.recommended_tier.value,
            model_id,
            complexity.overall_score,
        )

        # Return the complete routing decision
        return RoutingDecision(
            query=query,
            complexity=complexity,
            selected_model_id=model_id,
            selected_tier=complexity.recommended_tier,
        )

    async def route_and_execute(
        self,
        query: Query,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> RouterResponse:
        """Analyze, route, and execute the query against the selected model.

        Performs the full pipeline: complexity analysis, tier selection,
        API dispatch, and cost estimation. This is the primary method for
        end-to-end query routing.

        Args:
            query: The user query to route and execute.
            system_prompt: Optional system prompt for the API call.
            max_tokens: Optional max tokens override for the response.

        Returns:
            RouterResponse with the model's answer, usage stats, and cost.

        Raises:
            RouterError: If the API call fails after all retries.
        """
        # First, determine the routing decision (analysis + tier selection)
        decision = self.route(query)

        # Log the API dispatch attempt
        logger.info(
            "Executing query against model %s (tier=%s)",
            decision.selected_model_id,
            decision.selected_tier.value,
        )

        try:
            # Send the query to the selected model via the API client
            result = await self._client.send_message(
                query_text=query.text,
                model_id=decision.selected_model_id,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
            )
        except (
            ClientAuthenticationError,
            ClientRateLimitError,
            ClientNetworkError,
            ClientAPIError,
        ) as err:
            # Wrap all client errors in RouterError for unified handling
            logger.error(
                "API call failed for model %s: %s",
                decision.selected_model_id,
                str(err),
            )
            raise RouterError(
                f"Failed to execute query against {decision.selected_model_id}: {err}"
            ) from err

        # Calculate the estimated cost based on token usage and model pricing
        estimated_cost = self._estimate_cost(
            tier=decision.selected_tier,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

        # Log successful execution with cost estimate
        logger.info(
            "Query executed successfully: model=%s, "
            "input_tokens=%d, output_tokens=%d, cost=$%.6f",
            result.model_id,
            result.input_tokens,
            result.output_tokens,
            estimated_cost,
        )

        # Return the complete response with all metadata
        return RouterResponse(
            text=result.text,
            model_id=result.model_id,
            tier=decision.selected_tier,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            estimated_cost=estimated_cost,
        )

    def _get_model_id(self, tier: ModelTier) -> str:
        """Look up the concrete model ID string for a given tier.

        Args:
            tier: The ModelTier enum value to look up.

        Returns:
            The model ID string configured for this tier.
        """
        # Map tier enum values to their configuration objects
        tier_to_config = {
            ModelTier.HAIKU: self._config.models.haiku,
            ModelTier.SONNET: self._config.models.sonnet,
            ModelTier.OPUS: self._config.models.opus,
        }
        # Return the model_id from the matching tier configuration
        return tier_to_config[tier].model_id

    def _estimate_cost(
        self,
        tier: ModelTier,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate estimated cost in USD based on token usage and model pricing.

        Args:
            tier: The model tier used (determines pricing).
            input_tokens: Number of input tokens consumed.
            output_tokens: Number of output tokens generated.

        Returns:
            Estimated cost in USD as a floating-point number.
        """
        # Map tier enum values to their configuration objects
        tier_to_config = {
            ModelTier.HAIKU: self._config.models.haiku,
            ModelTier.SONNET: self._config.models.sonnet,
            ModelTier.OPUS: self._config.models.opus,
        }
        # Get the pricing configuration for the selected tier
        model_config = tier_to_config[tier]

        # Calculate input cost (price is per million tokens)
        input_cost = (input_tokens / 1_000_000) * model_config.cost_per_million_input
        # Calculate output cost (price is per million tokens)
        output_cost = (output_tokens / 1_000_000) * model_config.cost_per_million_output

        # Return the total estimated cost
        return input_cost + output_cost

    async def close(self) -> None:
        """Close the underlying API client and release resources.

        Should be called when the router is no longer needed to prevent
        resource leaks from open HTTP connections.
        """
        # Delegate resource cleanup to the client wrapper
        await self._client.close()
        # Log the router shutdown
        logger.info("QueryRouter closed")
