# Configuration loader module — reads and validates YAML configuration files
"""Load, validate, and provide access to application configuration from YAML."""

from __future__ import annotations  # Enable modern type annotations

import logging  # Standard library logging for config-phase messages
import os  # Environment variable access for config path override
from pathlib import Path  # Cross-platform file path handling

import yaml  # YAML parsing for configuration files
from pydantic import ValidationError  # Structured validation error reporting

from llm_router.config.schema import AppConfig  # Root configuration model

# Module-level logger for configuration loading diagnostics
logger = logging.getLogger(__name__)

# Environment variable name for overriding the config file path
CONFIG_ENV_VAR = "LLM_ROUTER_CONFIG"

# Default config path relative to the project root directory
DEFAULT_CONFIG_PATH = Path("config/settings.yaml")


class ConfigurationError(Exception):
    """Raised when configuration cannot be loaded or fails validation.

    This wraps all possible failure modes (missing file, invalid YAML,
    schema validation errors) into a single exception type for callers.
    """

    pass


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate configuration from a YAML file.

    Resolution order for the config file path:
    1. Explicit config_path argument (highest priority)
    2. LLM_ROUTER_CONFIG environment variable
    3. Default path: config/settings.yaml relative to project root

    Args:
        config_path: Optional explicit path to the YAML config file.

    Returns:
        A fully validated AppConfig instance ready for use.

    Raises:
        ConfigurationError: If the file cannot be found, read, parsed,
            or if the content fails schema validation.
    """
    # Resolve the actual file path from arguments, env var, or default
    resolved_path = _resolve_config_path(config_path)
    # Log which config file is being loaded for debugging
    logger.info("Loading configuration from: %s", resolved_path)
    # Read and parse the YAML content into a raw dictionary
    raw_config = _read_yaml(resolved_path)
    # Validate the raw dictionary against the Pydantic schema
    validated_config = _validate_config(raw_config)
    # Log successful configuration loading
    logger.info("Configuration loaded and validated successfully")
    # Return the fully validated configuration object
    return validated_config


def _resolve_config_path(config_path: Path | None) -> Path:
    """Resolve the configuration file path from arguments, env, or default.

    Args:
        config_path: Explicitly provided path, or None to use fallbacks.

    Returns:
        The resolved Path to the configuration file.

    Raises:
        ConfigurationError: If the resolved path does not exist.
    """
    # Use explicit argument if provided (highest priority)
    if config_path is not None:
        resolved = Path(config_path)
    # Check environment variable override (second priority)
    elif CONFIG_ENV_VAR in os.environ:
        resolved = Path(os.environ[CONFIG_ENV_VAR])
    # Fall back to default relative path (lowest priority)
    else:
        resolved = DEFAULT_CONFIG_PATH

    # Verify the resolved path actually exists on disk
    if not resolved.exists():
        raise ConfigurationError(
            f"Configuration file not found at: {resolved}. "
            f"Set the {CONFIG_ENV_VAR} environment variable or provide an explicit path."
        )

    # Return the validated path
    return resolved


def _read_yaml(path: Path) -> dict:
    """Read and parse a YAML file into a Python dictionary.

    Uses yaml.safe_load() to prevent arbitrary code execution from YAML.

    Args:
        path: Path to the YAML file to read.

    Returns:
        Parsed dictionary from the YAML content.

    Raises:
        ConfigurationError: If the file cannot be read or contains invalid YAML.
    """
    try:
        # Open the file with explicit UTF-8 encoding for cross-platform support
        with open(path, "r", encoding="utf-8") as config_file:
            # Use safe_load to prevent YAML deserialization attacks
            content = yaml.safe_load(config_file)
    except OSError as err:
        # Wrap file system errors (permissions, IO errors) in our exception type
        raise ConfigurationError(
            f"Cannot read configuration file at {path}: {err}"
        ) from err
    except yaml.YAMLError as err:
        # Wrap YAML parsing errors with context about the file
        raise ConfigurationError(
            f"Invalid YAML in configuration file {path}: {err}"
        ) from err

    # Ensure the parsed content is a dictionary (not null, not a scalar)
    if not isinstance(content, dict):
        raise ConfigurationError(
            f"Configuration file {path} must contain a YAML mapping at the top level"
        )

    # Return the parsed configuration dictionary
    return content


def _validate_config(raw: dict) -> AppConfig:
    """Validate a raw dictionary against the Pydantic AppConfig schema.

    Args:
        raw: Dictionary parsed from the YAML configuration file.

    Returns:
        A validated AppConfig instance.

    Raises:
        ConfigurationError: If validation fails with details about which
            fields are invalid and why.
    """
    try:
        # Construct the Pydantic model which triggers all validators
        config = AppConfig(**raw)
    except ValidationError as err:
        # Format validation errors into a human-readable message
        error_details = "; ".join(
            f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}"
            for e in err.errors()
        )
        # Wrap in our exception type with full details
        raise ConfigurationError(
            f"Configuration validation failed: {error_details}"
        ) from err

    # Return the successfully validated configuration
    return config
