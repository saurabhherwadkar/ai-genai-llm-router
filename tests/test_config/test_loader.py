# Test configuration loader — validates config loading and error handling
"""Unit tests for configuration loading, validation, and error paths."""

from __future__ import annotations  # Enable modern type annotations

import os  # Environment variable manipulation
from pathlib import Path  # Cross-platform path handling
from unittest.mock import patch  # Mocking for environment isolation

import pytest  # Test framework

from llm_router.config.loader import (
    CONFIG_ENV_VAR,
    ConfigurationError,
    load_config,
)
from llm_router.config.schema import AppConfig


class TestLoadConfig:
    """Tests for the load_config function."""

    def test_load_default_config_successfully(self, config_path: Path) -> None:
        """Verify the default config file loads and validates correctly."""
        # Load the actual project config file
        config = load_config(config_path)
        # Verify it returns an AppConfig instance
        assert isinstance(config, AppConfig)
        # Verify model IDs are populated correctly
        assert config.models.haiku.model_id == "claude-haiku-4-5"

    def test_load_config_with_explicit_path(self, config_path: Path) -> None:
        """Verify explicit path argument takes priority."""
        # Explicit path should load successfully
        config = load_config(config_path)
        assert config.models.sonnet.model_id == "claude-sonnet-4-6"

    def test_missing_file_raises_configuration_error(self, tmp_path: Path) -> None:
        """Verify ConfigurationError for non-existent file."""
        # Non-existent path should raise ConfigurationError
        fake_path = tmp_path / "nonexistent.yaml"
        with pytest.raises(ConfigurationError, match="not found"):
            load_config(fake_path)

    def test_invalid_yaml_raises_configuration_error(self, tmp_path: Path) -> None:
        """Verify ConfigurationError for malformed YAML."""
        # Write invalid YAML content to a temp file
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text("{{invalid: yaml: [[[", encoding="utf-8")
        # Malformed YAML should raise ConfigurationError
        with pytest.raises(ConfigurationError, match="Invalid YAML"):
            load_config(bad_yaml)

    def test_empty_file_raises_configuration_error(self, tmp_path: Path) -> None:
        """Verify ConfigurationError for empty YAML file."""
        # Empty file parses as None which is not a dict
        empty_yaml = tmp_path / "empty.yaml"
        empty_yaml.write_text("", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="mapping"):
            load_config(empty_yaml)

    def test_validation_error_for_missing_fields(self, tmp_path: Path) -> None:
        """Verify ConfigurationError when required fields are missing."""
        # Minimal YAML missing required fields
        partial_yaml = tmp_path / "partial.yaml"
        partial_yaml.write_text("models:\n  haiku:\n    model_id: test\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="validation failed"):
            load_config(partial_yaml)

    def test_env_var_override(self, config_path: Path) -> None:
        """Verify LLM_ROUTER_CONFIG environment variable is respected."""
        # Set the env var to the known-good config path
        with patch.dict(os.environ, {CONFIG_ENV_VAR: str(config_path)}):
            config = load_config(None)
            assert isinstance(config, AppConfig)

    def test_env_var_missing_file_raises_error(self) -> None:
        """Verify ConfigurationError when env var points to missing file."""
        # Env var pointing to non-existent file should error
        with patch.dict(os.environ, {CONFIG_ENV_VAR: "/nonexistent/path.yaml"}):
            with pytest.raises(ConfigurationError, match="not found"):
                load_config(None)


class TestConfigValidation:
    """Tests for configuration schema validation rules."""

    def test_valid_config_from_dict(self, test_config_dict: dict) -> None:
        """Verify a valid config dictionary passes validation."""
        # The test fixture dict should validate successfully
        config = AppConfig(**test_config_dict)
        assert config.routing.haiku_max_threshold == 0.3

    def test_invalid_threshold_ordering(self, test_config_dict: dict) -> None:
        """Verify validation rejects sonnet threshold <= haiku threshold."""
        # Sonnet threshold must be greater than haiku threshold
        test_config_dict["routing"]["sonnet_max_threshold"] = 0.2
        test_config_dict["routing"]["haiku_max_threshold"] = 0.3
        with pytest.raises(Exception):
            AppConfig(**test_config_dict)

    def test_weights_not_summing_to_one(self, test_config_dict: dict) -> None:
        """Verify validation rejects weights that don't sum to 1.0."""
        # Weights summing to more than 1.0 should fail
        test_config_dict["analysis"]["weights"]["length"] = 0.5
        with pytest.raises(Exception):
            AppConfig(**test_config_dict)

    def test_negative_cost_rejected(self, test_config_dict: dict) -> None:
        """Verify negative cost values are rejected."""
        # Costs must be non-negative
        test_config_dict["models"]["haiku"]["cost_per_million_input"] = -1.0
        with pytest.raises(Exception):
            AppConfig(**test_config_dict)

    def test_invalid_log_level_rejected(self, test_config_dict: dict) -> None:
        """Verify invalid log level strings are rejected."""
        # Only DEBUG, INFO, WARNING, ERROR are valid
        test_config_dict["logging"]["level"] = "VERBOSE"
        with pytest.raises(Exception):
            AppConfig(**test_config_dict)

    def test_invalid_log_format_rejected(self, test_config_dict: dict) -> None:
        """Verify invalid log format strings are rejected."""
        # Only "json" and "text" are valid
        test_config_dict["logging"]["format"] = "xml"
        with pytest.raises(Exception):
            AppConfig(**test_config_dict)
