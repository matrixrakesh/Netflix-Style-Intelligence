"""Concrete preprocessor for Netflix Movie catalogue records."""

from __future__ import annotations

import pandas as pd

from netflix_intelligence.config.settings import PreprocessingConfig
from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.preprocessing.base import BaseCataloguePreprocessor
from netflix_intelligence.preprocessing.scaler import FeatureScaler
from netflix_intelligence.preprocessing.transformers import (
    CommaListCounter,
    DurationParser,
    MaturityMapper,
)


class MoviePreprocessor(BaseCataloguePreprocessor):
    """Preprocesses Movie rows into minutes, maturity, genres, countries, and age."""

    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        scaler: FeatureScaler | None = None,
    ) -> None:
        cfg = config or PreprocessingConfig(min_duration=40.0, max_duration=240.0)
        super().__init__(config=cfg, scaler=scaler)
        self._duration_parser = DurationParser(source_col="duration", target_col="minutes")
        self._maturity_mapper = MaturityMapper(source_col="rating", target_col="maturity")
        self._genre_counter = CommaListCounter(
            source_col="listed_in",
            target_col="n_genres",
            missing_default=1,
            strict_comma_count=self._config.strict_comma_count,
        )
        self._country_counter = CommaListCounter(
            source_col="country",
            target_col="n_countries",
            missing_default=self._config.default_missing_country_count,
            strict_comma_count=self._config.strict_comma_count,
        )

    @property
    def media_type(self) -> MediaType:
        return MediaType.MOVIE

    def _extract_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["minutes"] = self._duration_parser.extract(out)
        out["maturity"] = self._maturity_mapper.extract(out)
        out["n_genres"] = self._genre_counter.extract(out)
        out["n_countries"] = self._country_counter.extract(out)
        out["age"] = self._config.reference_year - out["release_year"].astype("float64")
        return out

    def _apply_domain_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.dropna(subset=["maturity", "minutes"]).copy()
        if self._config.min_duration is not None:
            cleaned = cleaned[cleaned["minutes"] >= self._config.min_duration]
        if self._config.max_duration is not None:
            cleaned = cleaned[cleaned["minutes"] <= self._config.max_duration]
        return cleaned
