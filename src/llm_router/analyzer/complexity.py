# Complexity analyzer module — orchestrates signal extraction and scoring
"""Query complexity analyzer that combines multiple weighted signals.

This is the brain of the router — it examines a query across six dimensions,
computes a weighted aggregate score, and recommends a model tier.
"""

from __future__ import annotations  # Enable modern type annotations

from llm_router.analyzer import signals  # Individual signal extraction functions
from llm_router.config.schema import AppConfig  # Application configuration
from llm_router.models.data_models import (  # Data models for results
    ComplexityResult,
    ComplexitySignal,
    ModelTier,
    Query,
)
from llm_router.utils.logging import get_logger  # Module-scoped logger

# Module-level logger for complexity analysis diagnostics
logger = get_logger("analyzer.complexity")


class ComplexityAnalyzer:
    """Analyzes query complexity using multiple weighted signals.

    The analyzer extracts six independent complexity signals from the query
    text, computes a weighted aggregate score, and maps that score to a
    recommended model tier using configured thresholds.

    Attributes:
        _config: Application configuration containing weights and thresholds.
        _signal_extractors: Ordered list of (name, function) pairs for signals.
    """

    def __init__(self, config: AppConfig) -> None:
        """Initialize the complexity analyzer with application configuration.

        Args:
            config: Complete application configuration containing analysis
                weights, thresholds, and domain keyword lists.
        """
        # Store the full configuration for access to routing thresholds
        self._config = config
        # Register all signal extractor functions with their weight names
        self._signal_extractors = [
            ("length", signals.score_length),
            ("vocabulary", signals.score_vocabulary),
            ("domain_keywords", signals.score_domain_keywords),
            ("question_type", signals.score_question_type),
            ("code_math_presence", signals.score_code_math_presence),
            ("multi_step_reasoning", signals.score_multi_step_reasoning),
        ]

    def analyze(self, query: Query) -> ComplexityResult:
        """Analyze the complexity of a query across all signal dimensions.

        Extracts all six complexity signals, computes the weighted aggregate
        score, determines the recommended model tier, and builds a
        human-readable reasoning explanation.

        Args:
            query: The query to analyze for complexity.

        Returns:
            ComplexityResult containing the overall score, individual signals,
            recommended tier, and reasoning explanation.
        """
        # Log the start of analysis at debug level for diagnostics
        logger.debug("Analyzing complexity for query: %s...", query.text[:50])

        # Extract all complexity signals from the query text
        extracted_signals: list[ComplexitySignal] = []
        for name, extractor_fn in self._signal_extractors:
            # Call each extractor function with the query text and config
            signal = extractor_fn(query.text, self._config.analysis)
            # Collect the extracted signal for aggregation
            extracted_signals.append(signal)
            # Log each signal score at debug level
            logger.debug(
                "Signal '%s': score=%.2f, reason=%s",
                signal.name,
                signal.score,
                signal.explanation,
            )

        # Build a mapping of signal names to scores for weighted calculation
        signal_scores = {signal.name: signal.score for signal in extracted_signals}

        # Compute the weighted aggregate complexity score
        overall_score = self._compute_weighted_score(signal_scores)

        # Map the aggregate score to a model tier using thresholds
        recommended_tier = self._determine_tier(overall_score)

        # Build the human-readable reasoning explanation
        reasoning = self._build_reasoning(
            extracted_signals, recommended_tier, overall_score
        )

        # Log the final analysis result at info level
        logger.info(
            "Complexity analysis complete: score=%.3f, tier=%s",
            overall_score,
            recommended_tier.value,
        )

        # Return the complete analysis result
        return ComplexityResult(
            overall_score=overall_score,
            signals=extracted_signals,
            recommended_tier=recommended_tier,
            reasoning=reasoning,
        )

    def _compute_weighted_score(self, signal_scores: dict[str, float]) -> float:
        """Compute the weighted sum of all signal scores.

        Each signal's score is multiplied by its configured weight, and
        the products are summed to produce the overall complexity score.

        Args:
            signal_scores: Mapping of signal names to their normalized scores.

        Returns:
            Weighted aggregate score between 0.0 and 1.0.
        """
        # Get the configured weights for each signal
        weights = self._config.analysis.weights
        # Map weight field names to their configured values
        weight_values = {
            "length": weights.length,
            "vocabulary": weights.vocabulary,
            "domain_keywords": weights.domain_keywords,
            "question_type": weights.question_type,
            "code_math_presence": weights.code_math_presence,
            "multi_step_reasoning": weights.multi_step_reasoning,
        }

        # Compute the weighted sum of all signal scores
        weighted_sum = sum(
            signal_scores.get(name, 0.0) * weight
            for name, weight in weight_values.items()
        )

        # Clamp the result to the valid 0.0 to 1.0 range
        return min(1.0, max(0.0, weighted_sum))

    def _determine_tier(self, score: float) -> ModelTier:
        """Map a complexity score to the appropriate model tier.

        Uses configured thresholds to determine tier boundaries:
        - score <= haiku_max_threshold → HAIKU
        - score <= sonnet_max_threshold → SONNET
        - score > sonnet_max_threshold → OPUS

        Args:
            score: The overall complexity score between 0.0 and 1.0.

        Returns:
            The ModelTier enum value for the recommended model.
        """
        # Get the configured routing thresholds
        routing = self._config.routing

        # Route to Haiku for scores at or below the haiku threshold
        if score <= routing.haiku_max_threshold:
            return ModelTier.HAIKU

        # Route to Sonnet for scores at or below the sonnet threshold
        if score <= routing.sonnet_max_threshold:
            return ModelTier.SONNET

        # Route to Opus for scores above all thresholds
        return ModelTier.OPUS

    def _build_reasoning(
        self,
        signal_list: list[ComplexitySignal],
        tier: ModelTier,
        overall_score: float,
    ) -> str:
        """Generate a human-readable explanation of the routing decision.

        Summarizes the key contributing signals and explains why the
        selected tier is appropriate for this query.

        Args:
            signal_list: All extracted complexity signals with scores.
            tier: The recommended model tier.
            overall_score: The computed aggregate complexity score.

        Returns:
            Multi-line string explaining the routing decision.
        """
        # Sort signals by score descending to highlight top contributors
        sorted_signals = sorted(signal_list, key=lambda s: s.score, reverse=True)

        # Build the reasoning string with top contributing signals
        top_signals = sorted_signals[:3]
        # Format each top signal as a readable line
        signal_descriptions = [
            f"  - {s.name}: {s.score:.2f} ({s.explanation})"
            for s in top_signals
        ]

        # Compose the full reasoning explanation
        reasoning = (
            f"Overall complexity score: {overall_score:.3f}\n"
            f"Recommended tier: {tier.value}\n"
            f"Top contributing signals:\n"
            + "\n".join(signal_descriptions)
        )

        # Return the complete reasoning string
        return reasoning
