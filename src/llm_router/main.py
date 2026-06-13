# Main module — application entry point and dependency wiring
"""Application entry point that wires dependencies and exposes the router.

This module serves as the composition root — it creates and configures all
components, wires them together, and provides convenience functions for
common usage patterns.

Usage:
    python -m llm_router.main "Your query text here"
"""

from __future__ import annotations  # Enable modern type annotations

import asyncio  # Async event loop for API calls
import sys  # Command-line argument access
from pathlib import Path  # Cross-platform file path handling

from llm_router.config.loader import ConfigurationError, load_config  # Config loading
from llm_router.models.data_models import Query, RoutingDecision, RouterResponse  # Data models
from llm_router.router.router import QueryRouter, RouterError  # Router and its error
from llm_router.utils.logging import setup_logging  # Logging initialization


def create_router(config_path: Path | None = None) -> QueryRouter:
    """Create a fully configured QueryRouter instance.

    This is the main factory function — it loads configuration, sets up
    logging, and initializes the router with all dependencies wired.

    Args:
        config_path: Optional path to the YAML configuration file.
            If None, uses LLM_ROUTER_CONFIG env var or default path.

    Returns:
        A ready-to-use QueryRouter instance.

    Raises:
        ConfigurationError: If configuration cannot be loaded or is invalid.
    """
    # Load and validate the application configuration
    config = load_config(config_path)
    # Initialize structured logging with configured level and format
    setup_logging(config.logging)
    # Create and return the fully configured router
    return QueryRouter(config)


def analyze_query(text: str, config_path: Path | None = None) -> RoutingDecision:
    """Analyze a query and return the routing decision without executing.

    Convenience function for inspecting what tier a query would route to
    without actually sending it to the API.

    Args:
        text: The query text to analyze.
        config_path: Optional path to the configuration file.

    Returns:
        RoutingDecision with complexity analysis and model selection.

    Raises:
        ConfigurationError: If configuration cannot be loaded.
        ValueError: If the query text is invalid.
    """
    # Create the router with all dependencies
    router = create_router(config_path)
    # Create a Query object from the raw text (validates input)
    query = Query(text=text)
    # Perform analysis and return the routing decision
    return router.route(query)


async def route_query(
    text: str,
    config_path: Path | None = None,
    system_prompt: str | None = None,
) -> RouterResponse:
    """Route and execute a single query end-to-end.

    Convenience function that handles the full lifecycle: configuration,
    analysis, routing, API call, and cleanup.

    Args:
        text: The query text to route and execute.
        config_path: Optional path to the configuration file.
        system_prompt: Optional system prompt for the API call.

    Returns:
        RouterResponse with the model's answer and usage metadata.

    Raises:
        ConfigurationError: If configuration cannot be loaded.
        RouterError: If the API call fails.
        ValueError: If the query text is invalid.
    """
    # Create the router with all dependencies
    router = create_router(config_path)
    # Create a Query object from the raw text
    query = Query(text=text)

    try:
        # Execute the full routing pipeline (analysis + API call)
        response = await router.route_and_execute(
            query=query,
            system_prompt=system_prompt,
        )
        # Return the complete response
        return response
    finally:
        # Always close the router to release HTTP connections
        await router.close()


def main() -> None:
    """CLI entry point for running a single query from the command line.

    Reads the query from command-line arguments, routes it to the
    appropriate model, and prints the result with metadata.

    Usage:
        python -m llm_router.main "What is the capital of France?"
    """
    # Collect query text from command-line arguments
    if len(sys.argv) > 1:
        query_text = " ".join(sys.argv[1:])
    else:
        # Default demo query if no arguments provided
        query_text = "What is the capital of France?"
        print(f"No query provided. Using default: '{query_text}'")
        print()

    try:
        # First show the routing analysis (no API call)
        decision = analyze_query(query_text)
        # Print the routing decision details
        print("=" * 60)
        print("ROUTING ANALYSIS")
        print("=" * 60)
        print(f"Query: {query_text[:80]}{'...' if len(query_text) > 80 else ''}")
        print(f"Complexity Score: {decision.complexity.overall_score:.3f}")
        print(f"Selected Tier: {decision.selected_tier.value.upper()}")
        print(f"Selected Model: {decision.selected_model_id}")
        print()
        print("Signal Breakdown:")
        # Print each signal's contribution
        for signal in decision.complexity.signals:
            bar = "█" * int(signal.score * 20)
            print(f"  {signal.name:25s} {signal.score:.2f} {bar}")
        print()
        print("Reasoning:")
        print(decision.complexity.reasoning)
        print("=" * 60)

        # Execute the query against the selected model
        print("\nExecuting query against selected model...")
        response = asyncio.run(route_query(query_text))
        # Print the response with usage metadata
        print()
        print("=" * 60)
        print("RESPONSE")
        print("=" * 60)
        print(f"Model: {response.model_id} ({response.tier.value})")
        print(f"Tokens: {response.input_tokens} in / {response.output_tokens} out")
        print(f"Estimated Cost: ${response.estimated_cost:.6f}")
        print("-" * 60)
        print(response.text)
        print("=" * 60)

    except ConfigurationError as err:
        # Handle configuration errors with user-friendly message
        print(f"Configuration Error: {err}", file=sys.stderr)
        sys.exit(1)
    except RouterError as err:
        # Handle routing/API errors with user-friendly message
        print(f"Router Error: {err}", file=sys.stderr)
        sys.exit(2)
    except ValueError as err:
        # Handle input validation errors
        print(f"Input Error: {err}", file=sys.stderr)
        sys.exit(3)


# Allow running as a module: python -m llm_router.main
if __name__ == "__main__":
    main()
