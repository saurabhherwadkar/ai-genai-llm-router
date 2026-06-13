# Analyzer package — query complexity analysis engine
"""Complexity analysis engine that scores queries across multiple dimensions."""

# Re-export the primary analyzer interface
from llm_router.analyzer.complexity import ComplexityAnalyzer

# Define the public API of this package
__all__ = ["ComplexityAnalyzer"]
