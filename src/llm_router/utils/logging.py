# Logging utility module — configures structured logging for the application
"""Structured logging setup with configurable levels and JSON/text formats."""

from __future__ import annotations  # Enable modern type annotations

import json  # JSON serialization for structured log format
import logging  # Python standard library logging framework
import sys  # Access to stdout for console output
from datetime import datetime, timezone  # UTC timestamp generation
from typing import Any  # Generic type annotations

from llm_router.config.schema import LoggingConfig  # Logging settings model

# Root logger name for the entire application
ROOT_LOGGER_NAME = "llm_router"

# Flag to prevent duplicate handler attachment on repeated setup calls
_logging_configured = False


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects for machine parsing.

    Each log entry becomes a JSON object with timestamp, level, logger name,
    message, and any additional context fields attached to the record.
    """

    def __init__(self, include_timestamp: bool = True) -> None:
        """Initialize the JSON formatter.

        Args:
            include_timestamp: Whether to include ISO 8601 timestamps in output.
        """
        # Call parent constructor with no format string (we handle formatting)
        super().__init__()
        # Store timestamp preference for use in format method
        self._include_timestamp = include_timestamp

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as a single-line JSON string.

        Args:
            record: The log record to format.

        Returns:
            JSON-encoded string representing the log entry.
        """
        # Build the base log entry dictionary with required fields
        log_entry: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Conditionally add UTC timestamp in ISO 8601 format
        if self._include_timestamp:
            log_entry["timestamp"] = (
                datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            )

        # Include exception traceback if present on the record
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Include any extra fields attached to the log record
        if hasattr(record, "extra_data"):
            log_entry["context"] = record.extra_data

        # Serialize to compact single-line JSON (no pretty printing)
        return json.dumps(log_entry, default=str, ensure_ascii=False)


class StructuredTextFormatter(logging.Formatter):
    """Formats log records as human-readable text for development use.

    Output format: [TIMESTAMP] LEVEL logger_name: message
    """

    def __init__(self, include_timestamp: bool = True) -> None:
        """Initialize the text formatter.

        Args:
            include_timestamp: Whether to include timestamps in output.
        """
        # Build the format string based on timestamp preference
        if include_timestamp:
            fmt = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
        else:
            fmt = "[%(levelname)-8s] %(name)s: %(message)s"
        # Initialize parent with the constructed format string
        super().__init__(fmt=fmt, datefmt="%Y-%m-%dT%H:%M:%S")


def setup_logging(config: LoggingConfig) -> logging.Logger:
    """Configure and return the application root logger.

    This should be called once at application startup. Subsequent calls
    are no-ops to prevent duplicate handler attachment.

    Args:
        config: Logging configuration from the application settings.

    Returns:
        The configured root logger for the application.
    """
    # Use module-level flag to prevent duplicate setup
    global _logging_configured

    # Skip reconfiguration if already set up (idempotent)
    if _logging_configured:
        return logging.getLogger(ROOT_LOGGER_NAME)

    # Get or create the root application logger
    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    # Set the minimum log level from configuration
    root_logger.setLevel(getattr(logging, config.level))
    # Prevent log propagation to the Python root logger
    root_logger.propagate = False

    # Select the appropriate formatter based on configured format
    if config.format == "json":
        formatter: logging.Formatter = StructuredJsonFormatter(
            include_timestamp=config.include_timestamp
        )
    else:
        formatter = StructuredTextFormatter(
            include_timestamp=config.include_timestamp
        )

    # Always add a console handler writing to stdout
    console_handler = logging.StreamHandler(sys.stdout)
    # Apply the selected formatter to the console handler
    console_handler.setFormatter(formatter)
    # Attach the console handler to the root logger
    root_logger.addHandler(console_handler)

    # Optionally add a file handler if log_file path is configured
    if config.log_file:
        file_handler = logging.FileHandler(
            config.log_file, encoding="utf-8"
        )
        # Apply the same formatter to the file handler
        file_handler.setFormatter(formatter)
        # Attach the file handler to the root logger
        root_logger.addHandler(file_handler)

    # Mark logging as configured to prevent duplicate setup
    _logging_configured = True

    # Return the configured root logger
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger scoped to a specific module.

    Creates a logger in the application hierarchy (llm_router.module_name)
    which inherits the root logger's configuration.

    Args:
        name: The module name to create a child logger for.

    Returns:
        A logger instance scoped to the specified module.
    """
    # Create a child logger under the application root namespace
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def reset_logging() -> None:
    """Reset logging configuration state for testing purposes.

    Removes all handlers and resets the configured flag so setup_logging
    can be called again. Only use in test fixtures.
    """
    # Access the module-level configuration flag
    global _logging_configured
    # Get the root application logger
    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    # Remove all attached handlers to prevent duplicates
    root_logger.handlers.clear()
    # Reset the flag to allow fresh configuration
    _logging_configured = False
