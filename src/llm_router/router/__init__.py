# Router package — orchestrates query analysis and model dispatch
"""Query routing logic that maps complexity scores to model selections."""

# Re-export the primary router interface and error type
from llm_router.router.router import QueryRouter, RouterError

# Define the public API of this package
__all__ = ["QueryRouter", "RouterError"]
