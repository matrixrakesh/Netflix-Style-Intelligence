"""CSV implementation of DataLoader with schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.exceptions import DataLoadError, SchemaValidationError
from netflix_intelligence.ingestion.base import DataLoader

logger = get_logger(__name__)

REQUIRED_COLUMNS: frozenset[str] = frozenset({
    "type",
    "title",
    "release_year",
    "rating",
    "duration",
    "listed_in",
    "country",
})


class CsvCatalogueLoader(DataLoader):
    """Loads Netflix-style catalogue CSV snapshots and validates required schema."""

    def __init__(
        self,
        path: str | Path,
        *,
        required_columns: frozenset[str] = REQUIRED_COLUMNS,
        encoding: str = "utf-8",
    ) -> None:
        self._path = Path(path)
        self._required_columns = required_columns
        self._encoding = encoding

    @property
    def path(self) -> Path:
        """Return configured CSV path."""
        return self._path

    def load(self) -> pd.DataFrame:
        """Read CSV file and enforce non-empty, valid schema constraints."""
        if not self._path.exists():
            raise DataLoadError(
                "Catalogue CSV file does not exist",
                context={"path": str(self._path)},
            )
        if not self._path.is_file():
            raise DataLoadError(
                "Catalogue path is not a regular file",
                context={"path": str(self._path)},
            )

        try:
            df = pd.read_csv(self._path, encoding=self._encoding)
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError(
                "Catalogue CSV file is empty",
                context={"path": str(self._path)},
            ) from exc
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise DataLoadError(
                "Failed to parse catalogue CSV",
                context={"path": str(self._path), "error": str(exc)},
            ) from exc

        if df.empty:
            raise SchemaValidationError(
                "Catalogue CSV contains headers but zero rows",
                context={"path": str(self._path)},
            )

        missing = sorted(self._required_columns - set(df.columns))
        if missing:
            raise SchemaValidationError(
                "Catalogue CSV is missing required columns",
                context={"path": str(self._path), "missing_columns": missing},
            )

        logger.info(
            "Loaded catalogue dataset",
            extra={"path": str(self._path), "rows": len(df), "columns": len(df.columns)},
        )
        return df
