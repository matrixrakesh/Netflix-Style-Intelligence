"""Custom exception hierarchy for the Netflix-Style Intelligence package."""

from __future__ import annotations

from typing import Any


class CatalogueError(Exception):
    """Base exception for all domain and pipeline errors."""

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        """Initialize the exception with a message and optional structured context."""
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context or {}

    def __str__(self) -> str:
        if not self.context:
            return self.message
        ctx_str = ", ".join(f"{k}={v!r}" for k, v in self.context.items())
        return f"{self.message} ({ctx_str})"


class ConfigurationError(CatalogueError):
    """Raised when YAML or programmatic pipeline configuration is invalid."""


class DataLoadError(CatalogueError):
    """Raised when raw catalogue data cannot be read from storage."""


class SchemaValidationError(CatalogueError):
    """Raised when an input or processed DataFrame violates expected columns or types."""


class PreprocessingError(CatalogueError):
    """Raised when feature extraction, filtering, or scaling fails."""


class ClusteringConfigError(CatalogueError):
    """Raised when clustering hyperparameters (e.g., k, linkage) are invalid."""


class ModelNotFittedError(CatalogueError):
    """Raised when inference or inspection is attempted before fitting a model."""


class AuditError(CatalogueError):
    """Raised when fact-sheet construction or claim verification encounters invalid input."""
