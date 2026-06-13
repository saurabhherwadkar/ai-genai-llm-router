# Configuration schema module — Pydantic models that validate settings.yaml
"""Pydantic validation models for the application configuration structure."""

from __future__ import annotations  # Enable modern type annotations

from pydantic import BaseModel, Field, field_validator  # Validation framework


class ModelConfig(BaseModel):
    """Configuration for a single Claude model tier.

    Validates that all required fields are present and within valid ranges.
    """

    # The Anthropic API model identifier string
    model_id: str
    # Human-readable display name for logging and UI
    display_name: str
    # Maximum input context window size in tokens
    max_context_tokens: int = Field(gt=0)
    # Cost per million input tokens in USD
    cost_per_million_input: float = Field(ge=0)
    # Cost per million output tokens in USD
    cost_per_million_output: float = Field(ge=0)


class ModelsConfig(BaseModel):
    """Container for all three model tier configurations."""

    # Configuration for the Haiku tier (fastest, cheapest)
    haiku: ModelConfig
    # Configuration for the Sonnet tier (balanced)
    sonnet: ModelConfig
    # Configuration for the Opus tier (most capable)
    opus: ModelConfig


class RoutingConfig(BaseModel):
    """Routing threshold configuration controlling tier boundaries.

    Scores at or below haiku_max_threshold route to Haiku.
    Scores at or below sonnet_max_threshold route to Sonnet.
    Scores above sonnet_max_threshold route to Opus.
    """

    # Maximum complexity score that routes to Haiku
    haiku_max_threshold: float = Field(ge=0.0, le=1.0)
    # Maximum complexity score that routes to Sonnet
    sonnet_max_threshold: float = Field(ge=0.0, le=1.0)

    @field_validator("sonnet_max_threshold")
    @classmethod
    def sonnet_must_exceed_haiku(cls, v: float, info: Any) -> float:
        """Validate that Sonnet threshold is strictly greater than Haiku threshold."""
        # Ensure the threshold ordering invariant is maintained
        if "haiku_max_threshold" in info.data and v <= info.data["haiku_max_threshold"]:
            raise ValueError(
                "sonnet_max_threshold must be greater than haiku_max_threshold"
            )
        # Return the validated value unchanged
        return v


class AnalysisWeights(BaseModel):
    """Weights for each complexity signal — must sum to approximately 1.0.

    Each weight controls how much its corresponding signal contributes
    to the overall complexity score.
    """

    # Weight for query length signal
    length: float = Field(ge=0.0, le=1.0)
    # Weight for vocabulary richness signal
    vocabulary: float = Field(ge=0.0, le=1.0)
    # Weight for domain keyword presence signal
    domain_keywords: float = Field(ge=0.0, le=1.0)
    # Weight for question type classification signal
    question_type: float = Field(ge=0.0, le=1.0)
    # Weight for code or math content detection signal
    code_math_presence: float = Field(ge=0.0, le=1.0)
    # Weight for multi-step reasoning indicator signal
    multi_step_reasoning: float = Field(ge=0.0, le=1.0)

    @field_validator("multi_step_reasoning")
    @classmethod
    def weights_must_sum_to_one(cls, v: float, info: Any) -> float:
        """Validate that all six weights sum to approximately 1.0."""
        # Collect all previously validated weight values
        weight_keys = [
            "length",
            "vocabulary",
            "domain_keywords",
            "question_type",
            "code_math_presence",
        ]
        # Sum all weights including the current one being validated
        total = sum(info.data.get(k, 0.0) for k in weight_keys) + v
        # Allow small floating point tolerance around 1.0
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"Weights must sum to 1.0, got {total:.4f}")
        # Return the validated value unchanged
        return v


class LengthThresholds(BaseModel):
    """Word count boundaries for categorizing query length.

    Queries shorter than 'short' get low complexity scores.
    Queries between 'short' and 'medium' get moderate scores.
    Queries longer than 'long' get high complexity scores.
    """

    # Maximum word count considered "short" (low complexity)
    short: int = Field(gt=0)
    # Maximum word count considered "medium" (moderate complexity)
    medium: int = Field(gt=0)
    # Minimum word count considered "long" (high complexity)
    long: int = Field(gt=0)


class DomainKeywords(BaseModel):
    """Keyword lists for detecting domain-specific complexity in queries.

    Each list contains terms that indicate a particular domain or complexity type.
    """

    # Terms indicating technical/engineering content
    technical: list[str] = Field(default_factory=list)
    # Terms indicating academic/research content
    academic: list[str] = Field(default_factory=list)
    # Patterns indicating the presence of source code
    code_indicators: list[str] = Field(default_factory=list)
    # Terms indicating mathematical content
    math_indicators: list[str] = Field(default_factory=list)
    # Phrases indicating multi-step reasoning requirements
    multi_step_indicators: list[str] = Field(default_factory=list)


class AnalysisConfig(BaseModel):
    """Complete configuration for the complexity analysis engine."""

    # Signal weights controlling contribution to overall score
    weights: AnalysisWeights
    # Word count thresholds for length-based scoring
    length_thresholds: LengthThresholds
    # Keyword lists for domain detection
    domain_keywords: DomainKeywords


class ClientConfig(BaseModel):
    """Anthropic API client configuration for network behavior.

    The API key itself is read from the ANTHROPIC_API_KEY environment variable.
    """

    # Maximum number of retry attempts for failed requests
    max_retries: int = Field(ge=0, le=10, default=3)
    # Request timeout in seconds before aborting
    timeout_seconds: float = Field(gt=0, default=60.0)
    # Default maximum tokens in model response
    max_tokens_default: int = Field(gt=0, default=4096)


class LoggingConfig(BaseModel):
    """Logging configuration controlling verbosity and output format.

    Level hierarchy: DEBUG (most verbose) > INFO > WARNING > ERROR (least verbose).
    """

    # Minimum log level to emit (DEBUG, INFO, WARNING, ERROR)
    level: str = Field(default="INFO")
    # Output format: "json" for machine parsing, "text" for humans
    format: str = Field(default="json")
    # Whether to include ISO 8601 timestamps in log entries
    include_timestamp: bool = True
    # Optional file path for log output (null = stdout only)
    log_file: str | None = None

    @field_validator("level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Ensure log level is one of the valid Python logging levels."""
        # Define the set of acceptable log level strings
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR"}
        # Normalize to uppercase for case-insensitive comparison
        normalized = v.upper()
        # Reject invalid level strings with a clear error message
        if normalized not in valid_levels:
            raise ValueError(
                f"Invalid log level '{v}'. Must be one of: {valid_levels}"
            )
        # Return the normalized uppercase version
        return normalized

    @field_validator("format")
    @classmethod
    def validate_log_format(cls, v: str) -> str:
        """Ensure log format is either 'json' or 'text'."""
        # Define the set of acceptable format strings
        valid_formats = {"json", "text"}
        # Normalize to lowercase for case-insensitive comparison
        normalized = v.lower()
        # Reject invalid format strings with a clear error message
        if normalized not in valid_formats:
            raise ValueError(
                f"Invalid log format '{v}'. Must be one of: {valid_formats}"
            )
        # Return the normalized lowercase version
        return normalized


class AppConfig(BaseModel):
    """Root configuration model aggregating all configuration sections.

    This is the top-level structure that mirrors the settings.yaml file layout.
    """

    # Configuration for all three model tiers
    models: ModelsConfig
    # Complexity score thresholds for routing decisions
    routing: RoutingConfig
    # Signal analysis weights and keyword lists
    analysis: AnalysisConfig
    # API client network configuration
    client: ClientConfig
    # Logging verbosity and format settings
    logging: LoggingConfig


# Type alias needed for Pydantic's field_validator info parameter
from typing import Any  # noqa: E402
