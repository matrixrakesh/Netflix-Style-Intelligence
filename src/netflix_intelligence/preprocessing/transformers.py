"""Reusable single-responsibility feature extractors for catalogue data."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from netflix_intelligence.domain.enums import MaturityLevel
from netflix_intelligence.exceptions import PreprocessingError, SchemaValidationError
from netflix_intelligence.preprocessing.base import FeatureExtractor

DEFAULT_RATING_LEVELS: dict[str, int] = {
    "TV-Y": MaturityLevel.KIDS.value,
    "TV-Y7": MaturityLevel.KIDS.value,
    "TV-Y7-FV": MaturityLevel.KIDS.value,
    "G": MaturityLevel.KIDS.value,
    "TV-G": MaturityLevel.KIDS.value,
    "PG": MaturityLevel.PARENTAL_GUIDANCE.value,
    "TV-PG": MaturityLevel.PARENTAL_GUIDANCE.value,
    "PG-13": MaturityLevel.TEENS.value,
    "TV-14": MaturityLevel.TEENS.value,
    "R": MaturityLevel.ADULTS.value,
    "TV-MA": MaturityLevel.ADULTS.value,
    "NC-17": MaturityLevel.ADULTS.value,
    "UR": MaturityLevel.ADULTS.value,
    "NR": MaturityLevel.ADULTS.value,
}


class MaturityMapper(FeatureExtractor):
    """Maps categorical MPAA/TV age ratings to ordinal maturity levels (0..3)."""

    def __init__(
        self,
        *,
        rating_map: Mapping[str, int] | None = None,
        source_col: str = "rating",
        target_col: str = "maturity",
    ) -> None:
        self._rating_map: dict[str, int] = dict(rating_map or DEFAULT_RATING_LEVELS)
        self._source_col = source_col
        self._target_col = target_col

    @property
    def feature_name(self) -> str:
        return self._target_col

    def extract(self, df: pd.DataFrame) -> pd.Series:
        """Map ratings to float ordinal maturity levels (NaN where missing/unmapped)."""
        if self._source_col not in df.columns:
            raise SchemaValidationError(
                "Missing source column for MaturityMapper",
                context={"column": self._source_col},
            )
        normalized = df[self._source_col].astype("string").str.strip()
        return normalized.map(self._rating_map).astype("float64")


class DurationParser(FeatureExtractor):
    """Extracts leading numeric value from duration text (e.g. '93 min', '4 Seasons')."""

    def __init__(
        self,
        *,
        source_col: str = "duration",
        target_col: str = "duration_value",
        pattern: str = r"(\d+)",
    ) -> None:
        self._source_col = source_col
        self._target_col = target_col
        self._pattern = pattern

    @property
    def feature_name(self) -> str:
        return self._target_col

    def extract(self, df: pd.DataFrame) -> pd.Series:
        """Extract numeric duration values as float64."""
        if self._source_col not in df.columns:
            raise SchemaValidationError(
                "Missing source column for DurationParser",
                context={"column": self._source_col},
            )
        extracted = df[self._source_col].astype("string").str.extract(self._pattern, expand=False)
        try:
            return pd.to_numeric(extracted, errors="coerce").astype("float64")
        except (TypeError, ValueError) as exc:
            raise PreprocessingError(
                "Failed to parse numeric duration values",
                context={"column": self._source_col, "error": str(exc)},
            ) from exc


class CommaListCounter(FeatureExtractor):
    """Counts comma-separated items in a string column with missing-value fallback."""

    def __init__(
        self,
        *,
        source_col: str,
        target_col: str,
        missing_default: int = 1,
        strict_comma_count: bool = True,
    ) -> None:
        self._source_col = source_col
        self._target_col = target_col
        self._missing_default = missing_default
        self._strict_comma_count = strict_comma_count

    @property
    def feature_name(self) -> str:
        return self._target_col

    def extract(self, df: pd.DataFrame) -> pd.Series:
        """Count comma-separated tokens per row."""
        if self._source_col not in df.columns:
            raise SchemaValidationError(
                "Missing source column for CommaListCounter",
                context={"column": self._source_col},
            )

        series = df[self._source_col]
        is_missing = series.isna() | (series.astype("string").str.strip() == "")

        if self._strict_comma_count:
            counts = series.fillna("").astype(str).str.count(",") + 1
        else:
            counts = (
                series.fillna("")
                .astype(str)
                .apply(lambda raw: sum(1 for token in raw.split(",") if token.strip()))
            )

        counts = counts.where(~is_missing, other=self._missing_default)
        return counts.astype("int64")
