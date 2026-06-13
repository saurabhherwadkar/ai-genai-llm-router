# Test complexity analyzer — validates signal scoring and tier routing
"""Unit tests for the complexity analyzer and individual signal extractors."""

from __future__ import annotations  # Enable modern type annotations

import pytest  # Test framework

from llm_router.analyzer.complexity import ComplexityAnalyzer  # Main analyzer
from llm_router.analyzer.signals import (  # Individual signal functions
    score_code_math_presence,
    score_domain_keywords,
    score_length,
    score_multi_step_reasoning,
    score_question_type,
    score_vocabulary,
)
from llm_router.config.schema import AppConfig  # Configuration model
from llm_router.models.data_models import ComplexitySignal, ModelTier, Query  # Data models


class TestScoreLength:
    """Tests for the length signal extractor."""

    def test_short_query_gets_low_score(self, sample_config: AppConfig) -> None:
        """Verify short queries receive low complexity scores."""
        # Short factual question should score low
        signal = score_length("Hi there", sample_config.analysis)
        assert signal.score <= 0.2
        assert signal.name == "length"

    def test_long_query_gets_high_score(self, sample_config: AppConfig) -> None:
        """Verify long queries receive high complexity scores."""
        # Generate a long query text exceeding the "long" threshold (500+ words)
        long_text = "explain the concept " * 200
        signal = score_length(long_text, sample_config.analysis)
        assert signal.score >= 0.7

    def test_medium_query_gets_moderate_score(self, sample_config: AppConfig) -> None:
        """Verify medium-length queries receive moderate scores."""
        # Generate text around the medium threshold
        medium_text = "word " * 100
        signal = score_length(medium_text, sample_config.analysis)
        assert 0.2 <= signal.score <= 0.8

    def test_score_is_normalized(self, sample_config: AppConfig) -> None:
        """Verify score is always between 0.0 and 1.0."""
        # Even extremely long text should not exceed 1.0
        extreme_text = "word " * 10000
        signal = score_length(extreme_text, sample_config.analysis)
        assert 0.0 <= signal.score <= 1.0


class TestScoreVocabulary:
    """Tests for the vocabulary richness signal extractor."""

    def test_simple_vocabulary_low_score(self, sample_config: AppConfig) -> None:
        """Verify repetitive text gets low vocabulary score."""
        # Highly repetitive text has low type-token ratio
        repetitive = "the the the the the the the the"
        signal = score_vocabulary(repetitive, sample_config.analysis)
        assert signal.score <= 0.4

    def test_rich_vocabulary_high_score(self, sample_config: AppConfig) -> None:
        """Verify diverse vocabulary gets higher score."""
        # Text with many unique words has high type-token ratio
        diverse = "philosophy epistemology methodology implementation architecture"
        signal = score_vocabulary(diverse, sample_config.analysis)
        assert signal.score >= 0.4

    def test_empty_alphabetic_content(self, sample_config: AppConfig) -> None:
        """Verify non-alphabetic text returns zero score."""
        # Numeric-only text has no alphabetic words
        signal = score_vocabulary("12345 67890", sample_config.analysis)
        assert signal.score == 0.0

    def test_score_normalization(self, sample_config: AppConfig) -> None:
        """Verify score stays within valid range."""
        # Score must be between 0.0 and 1.0
        signal = score_vocabulary("test", sample_config.analysis)
        assert 0.0 <= signal.score <= 1.0


class TestScoreDomainKeywords:
    """Tests for the domain keyword signal extractor."""

    def test_no_keywords_zero_score(self, sample_config: AppConfig) -> None:
        """Verify text without domain keywords scores zero."""
        # Casual text without technical terms
        signal = score_domain_keywords("hello world how are you", sample_config.analysis)
        assert signal.score == 0.0

    def test_technical_keywords_boost_score(self, sample_config: AppConfig) -> None:
        """Verify technical keywords increase the score."""
        # Text with multiple technical keywords
        text = "design an algorithm with concurrency and optimization for scalability"
        signal = score_domain_keywords(text, sample_config.analysis)
        assert signal.score >= 0.5

    def test_code_indicators_detected(self, sample_config: AppConfig) -> None:
        """Verify code indicators contribute to the score."""
        # Text with code-like patterns
        text = "```python\ndef hello():\n    import os\n```"
        signal = score_domain_keywords(text, sample_config.analysis)
        assert signal.score >= 0.3

    def test_math_keywords_detected(self, sample_config: AppConfig) -> None:
        """Verify math indicators contribute to the score."""
        # Text with mathematical terminology
        text = "compute the integral and derivative of the equation"
        signal = score_domain_keywords(text, sample_config.analysis)
        assert signal.score >= 0.3


class TestScoreQuestionType:
    """Tests for the question type signal extractor."""

    def test_factual_question_low_score(self, sample_config: AppConfig) -> None:
        """Verify simple factual questions get low scores."""
        # Simple "what is" questions should score low
        signal = score_question_type("What is the capital of France?", sample_config.analysis)
        assert signal.score <= 0.2

    def test_analytical_question_medium_score(self, sample_config: AppConfig) -> None:
        """Verify analytical questions get moderate scores."""
        # "Why" and "explain" questions indicate moderate complexity
        signal = score_question_type(
            "Why does gravity cause objects to fall and explain the mechanism?",
            sample_config.analysis,
        )
        assert signal.score >= 0.3

    def test_reasoning_question_high_score(self, sample_config: AppConfig) -> None:
        """Verify deep reasoning questions get high scores."""
        # Design and implementation questions indicate high complexity
        signal = score_question_type(
            "Design and implement an optimized architecture for this system",
            sample_config.analysis,
        )
        assert signal.score >= 0.7

    def test_general_question_moderate_score(self, sample_config: AppConfig) -> None:
        """Verify questions without clear patterns get moderate scores."""
        # Ambiguous questions default to moderate complexity
        signal = score_question_type("Tell me about dogs", sample_config.analysis)
        assert 0.1 <= signal.score <= 0.5


class TestScoreCodeMathPresence:
    """Tests for the code/math presence signal extractor."""

    def test_no_code_or_math_zero_score(self, sample_config: AppConfig) -> None:
        """Verify plain text without code/math scores zero."""
        # Casual text with no code or math indicators
        signal = score_code_math_presence("How is the weather today?", sample_config.analysis)
        assert signal.score == 0.0

    def test_code_block_high_score(self, sample_config: AppConfig) -> None:
        """Verify code blocks produce high scores."""
        # Code fences are the strongest code indicator
        text = "Fix this code:\n```python\ndef foo():\n    return bar\n```"
        signal = score_code_math_presence(text, sample_config.analysis)
        assert signal.score >= 0.7

    def test_math_content_detected(self, sample_config: AppConfig) -> None:
        """Verify mathematical content is detected."""
        # Mathematical expressions and keywords
        text = "Solve this equation: f(x) = 2x + 3, find the integral and derivative"
        signal = score_code_math_presence(text, sample_config.analysis)
        assert signal.score >= 0.3

    def test_score_normalization(self, sample_config: AppConfig) -> None:
        """Verify score stays within valid range."""
        # Score must never exceed 1.0
        text = "```\nimport os\ndef foo():\n    class Bar:\n        return lambda x: x\n```"
        signal = score_code_math_presence(text, sample_config.analysis)
        assert 0.0 <= signal.score <= 1.0


class TestScoreMultiStepReasoning:
    """Tests for the multi-step reasoning signal extractor."""

    def test_no_indicators_zero_score(self, sample_config: AppConfig) -> None:
        """Verify text without multi-step indicators scores zero."""
        # Simple statement with no multi-step phrases
        signal = score_multi_step_reasoning("Hello world", sample_config.analysis)
        assert signal.score == 0.0

    def test_step_by_step_phrase_detected(self, sample_config: AppConfig) -> None:
        """Verify 'step by step' phrase boosts score."""
        # Explicit step-by-step request
        text = "Explain step by step how to solve this problem"
        signal = score_multi_step_reasoning(text, sample_config.analysis)
        assert signal.score >= 0.3

    def test_multiple_indicators_high_score(self, sample_config: AppConfig) -> None:
        """Verify multiple multi-step indicators produce high scores."""
        # Text with many reasoning indicators
        text = "Step by step, compare and contrast, then analyze and evaluate the trade-offs"
        signal = score_multi_step_reasoning(text, sample_config.analysis)
        assert signal.score >= 0.5

    def test_multiple_questions_boost_score(self, sample_config: AppConfig) -> None:
        """Verify multiple question marks boost the score."""
        # Multiple questions indicate multi-part reasoning needs
        text = "What is X? How does Y work? Why is Z important?"
        signal = score_multi_step_reasoning(text, sample_config.analysis)
        assert signal.score >= 0.1


class TestComplexityAnalyzer:
    """Tests for the ComplexityAnalyzer class."""

    def test_simple_query_routes_to_haiku(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify simple factual queries route to Haiku tier."""
        # Simple questions should score below haiku threshold
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(simple_query)
        assert result.recommended_tier == ModelTier.HAIKU
        assert result.overall_score <= 0.3

    def test_complex_query_routes_above_haiku(
        self, sample_config: AppConfig, complex_query: Query
    ) -> None:
        """Verify complex multi-step queries route above Haiku tier."""
        # Complex reasoning + code queries should score well above haiku threshold
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(complex_query)
        assert result.recommended_tier in (ModelTier.SONNET, ModelTier.OPUS)
        assert result.overall_score > 0.3

    def test_medium_query_scores_above_zero(
        self, sample_config: AppConfig, medium_query: Query
    ) -> None:
        """Verify medium complexity queries produce a non-trivial score."""
        # Analytical questions should score above baseline even when short
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(medium_query)
        assert result.overall_score > 0.1
        assert len(result.signals) == 6

    def test_result_contains_all_six_signals(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify analysis returns exactly six complexity signals."""
        # All six signal types should be present in the result
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(simple_query)
        assert len(result.signals) == 6
        # Verify expected signal names
        signal_names = {s.name for s in result.signals}
        expected_names = {
            "length",
            "vocabulary",
            "domain_keywords",
            "question_type",
            "code_math_presence",
            "multi_step_reasoning",
        }
        assert signal_names == expected_names

    def test_overall_score_is_normalized(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify overall score is between 0.0 and 1.0."""
        # Aggregate score must stay within valid range
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(simple_query)
        assert 0.0 <= result.overall_score <= 1.0

    def test_reasoning_is_populated(
        self, sample_config: AppConfig, simple_query: Query
    ) -> None:
        """Verify reasoning string is non-empty."""
        # Human-readable reasoning should be generated
        analyzer = ComplexityAnalyzer(sample_config)
        result = analyzer.analyze(simple_query)
        assert len(result.reasoning) > 0
        assert "score" in result.reasoning.lower() or "tier" in result.reasoning.lower()
