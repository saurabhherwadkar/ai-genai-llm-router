# Test data models module — validates data model construction and constraints
"""Unit tests for data models: construction, validation, and immutability."""

from __future__ import annotations  # Enable modern type annotations

import pytest  # Test framework

from llm_router.models.data_models import (
    ComplexityResult,
    ComplexitySignal,
    MessageResult,
    ModelTier,
    Query,
    QuestionType,
    RoutingDecision,
    RouterResponse,
)


class TestModelTier:
    """Tests for the ModelTier enumeration."""

    def test_haiku_value(self) -> None:
        """Verify Haiku tier has correct string value."""
        # ModelTier.HAIKU should equal the string "haiku"
        assert ModelTier.HAIKU == "haiku"

    def test_sonnet_value(self) -> None:
        """Verify Sonnet tier has correct string value."""
        # ModelTier.SONNET should equal the string "sonnet"
        assert ModelTier.SONNET == "sonnet"

    def test_opus_value(self) -> None:
        """Verify Opus tier has correct string value."""
        # ModelTier.OPUS should equal the string "opus"
        assert ModelTier.OPUS == "opus"

    def test_string_compatibility(self) -> None:
        """Verify StrEnum values can be used as plain strings."""
        # StrEnum values should work in string operations
        assert f"tier: {ModelTier.HAIKU}" == "tier: haiku"


class TestQuestionType:
    """Tests for the QuestionType enumeration."""

    def test_all_types_exist(self) -> None:
        """Verify all expected question types are defined."""
        # All six question type categories should be present
        expected = {"factual", "analytical", "creative", "reasoning", "code", "math"}
        actual = {qt.value for qt in QuestionType}
        assert actual == expected


class TestQuery:
    """Tests for the Query dataclass."""

    def test_valid_query_creation(self) -> None:
        """Verify a valid query can be created successfully."""
        # Normal text should create a Query without error
        query = Query(text="Hello, world!")
        assert query.text == "Hello, world!"

    def test_query_with_metadata(self) -> None:
        """Verify a query can be created with metadata."""
        # Metadata dictionary should be stored as provided
        metadata = {"source": "test", "user_id": "123"}
        query = Query(text="Test query", metadata=metadata)
        assert query.metadata == metadata

    def test_empty_string_raises_error(self) -> None:
        """Verify empty string raises ValueError."""
        # Empty strings should be rejected
        with pytest.raises(ValueError, match="cannot be empty"):
            Query(text="")

    def test_whitespace_only_raises_error(self) -> None:
        """Verify whitespace-only text raises ValueError."""
        # Whitespace-only strings should be rejected
        with pytest.raises(ValueError, match="cannot be empty"):
            Query(text="   \t\n  ")

    def test_query_is_immutable(self) -> None:
        """Verify frozen dataclass prevents attribute modification."""
        # Frozen dataclass should raise on attribute assignment
        query = Query(text="Test")
        with pytest.raises(AttributeError):
            query.text = "Modified"  # type: ignore[misc]

    def test_default_metadata_is_empty_dict(self) -> None:
        """Verify default metadata is an empty dictionary."""
        # Default metadata should be an empty dict
        query = Query(text="Test")
        assert query.metadata == {}


class TestComplexitySignal:
    """Tests for the ComplexitySignal dataclass."""

    def test_valid_signal_creation(self) -> None:
        """Verify a valid signal can be created."""
        # Normal parameters should create a signal without error
        signal = ComplexitySignal(name="test", score=0.5, explanation="Test reason")
        assert signal.name == "test"
        assert signal.score == 0.5
        assert signal.explanation == "Test reason"

    def test_minimum_score_boundary(self) -> None:
        """Verify score of 0.0 is accepted."""
        # Minimum boundary should be valid
        signal = ComplexitySignal(name="test", score=0.0, explanation="Min score")
        assert signal.score == 0.0

    def test_maximum_score_boundary(self) -> None:
        """Verify score of 1.0 is accepted."""
        # Maximum boundary should be valid
        signal = ComplexitySignal(name="test", score=1.0, explanation="Max score")
        assert signal.score == 1.0

    def test_score_below_zero_raises_error(self) -> None:
        """Verify negative score raises ValueError."""
        # Scores below 0.0 should be rejected
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            ComplexitySignal(name="test", score=-0.1, explanation="Invalid")

    def test_score_above_one_raises_error(self) -> None:
        """Verify score above 1.0 raises ValueError."""
        # Scores above 1.0 should be rejected
        with pytest.raises(ValueError, match="between 0.0 and 1.0"):
            ComplexitySignal(name="test", score=1.1, explanation="Invalid")

    def test_signal_is_immutable(self) -> None:
        """Verify frozen dataclass prevents modification."""
        # Frozen dataclass should raise on attribute assignment
        signal = ComplexitySignal(name="test", score=0.5, explanation="Test")
        with pytest.raises(AttributeError):
            signal.score = 0.8  # type: ignore[misc]


class TestComplexityResult:
    """Tests for the ComplexityResult dataclass."""

    def test_valid_result_creation(self) -> None:
        """Verify a complexity result can be created with all fields."""
        # Create a valid ComplexityResult with signals
        signals = [ComplexitySignal(name="length", score=0.3, explanation="Short")]
        result = ComplexityResult(
            overall_score=0.3,
            signals=signals,
            recommended_tier=ModelTier.HAIKU,
            reasoning="Simple query",
        )
        assert result.overall_score == 0.3
        assert result.recommended_tier == ModelTier.HAIKU
        assert len(result.signals) == 1


class TestRoutingDecision:
    """Tests for the RoutingDecision dataclass."""

    def test_routing_decision_construction(self) -> None:
        """Verify routing decision holds all components together."""
        # Build up a complete routing decision
        query = Query(text="Test query")
        complexity = ComplexityResult(
            overall_score=0.5,
            signals=[],
            recommended_tier=ModelTier.SONNET,
            reasoning="Medium complexity",
        )
        decision = RoutingDecision(
            query=query,
            complexity=complexity,
            selected_model_id="claude-sonnet-4-6",
            selected_tier=ModelTier.SONNET,
        )
        # Verify all fields are accessible
        assert decision.selected_model_id == "claude-sonnet-4-6"
        assert decision.selected_tier == ModelTier.SONNET


class TestRouterResponse:
    """Tests for the RouterResponse dataclass."""

    def test_response_construction(self) -> None:
        """Verify router response holds all metadata."""
        # Create a complete response with all fields
        response = RouterResponse(
            text="Paris is the capital of France.",
            model_id="claude-haiku-4-5",
            tier=ModelTier.HAIKU,
            input_tokens=15,
            output_tokens=8,
            estimated_cost=0.000055,
        )
        assert response.text == "Paris is the capital of France."
        assert response.tier == ModelTier.HAIKU
        assert response.estimated_cost == 0.000055


class TestMessageResult:
    """Tests for the MessageResult dataclass."""

    def test_message_result_construction(self) -> None:
        """Verify message result stores API response data."""
        # Create a message result mimicking an API response
        result = MessageResult(
            text="Response text",
            model_id="claude-haiku-4-5",
            input_tokens=100,
            output_tokens=50,
        )
        assert result.text == "Response text"
        assert result.input_tokens == 100
        assert result.output_tokens == 50
