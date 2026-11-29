"""Structured logging utilities for pipeline observability."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

_STANDARD_RECORD_ATTRS = frozenset({
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
})


class StructuredFormatter(logging.Formatter):
    """Formats log records as single-line JSON or readable key-value strings."""

    def __init__(self, *, json_format: bool = False) -> None:
        super().__init__()
        self._json_format = json_format

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat()
        extras: dict[str, Any] = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _STANDARD_RECORD_ATTRS and not k.startswith("_")
        }
        if self._json_format:
            payload: dict[str, Any] = {
                "timestamp": timestamp,
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            if extras:
                payload["context"] = extras
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload, default=str)

        base = f"{timestamp} | {record.levelname:<8} | {record.name} | {record.getMessage()}"
        if extras:
            kv = " ".join(f"{k}={v!r}" for k, v in extras.items())
            base = f"{base} | {kv}"
        if record.exc_info:
            base = f"{base}\n{self.formatException(record.exc_info)}"
        return base


def configure_logging(level: int | str = logging.INFO, *, json_format: bool = False) -> None:
    """Configure root package logger with structured formatting."""
    pkg_logger = logging.getLogger("netflix_intelligence")
    pkg_logger.setLevel(level)
    pkg_logger.handlers.clear()
    pkg_logger.propagate = False

    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(StructuredFormatter(json_format=json_format))
    pkg_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the package namespace."""
    if not name.startswith("netflix_intelligence"):
        name = f"netflix_intelligence.{name}"
    return logging.getLogger(name)
