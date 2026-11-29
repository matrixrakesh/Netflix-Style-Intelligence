"""Netflix-Style Intelligence: modular OOP unsupervised catalogue clustering."""

from netflix_intelligence.exceptions import (
    AuditError,
    CatalogueError,
    ClusteringConfigError,
    ConfigurationError,
    DataLoadError,
    ModelNotFittedError,
    PreprocessingError,
    SchemaValidationError,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AuditError",
    "CatalogueError",
    "ClusteringConfigError",
    "ConfigurationError",
    "DataLoadError",
    "ModelNotFittedError",
    "PreprocessingError",
    "SchemaValidationError",
]
