"""Concrete preprocessor for Netflix TV Show catalogue records."""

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


class TVShowPreprocessor(BaseCataloguePreprocessor):
    """Preprocesses TV Show rows into seasons, release_year, maturity, n_genres, n_countries."""

    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        scaler: FeatureScaler | None = None,
    ) -> None:
        cfg = config or PreprocessingConfig()
        super().__init__(config=cfg, scaler=scaler)
        self._duration_parser = DurationParser(source_col="duration", target_col="seasons")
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
        return MediaType.TV_SHOW

    def _extract_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["seasons"] = self._duration_parser.extract(out)
        out["maturity"] = self._maturity_mapper.extract(out)
        out["n_genres"] = self._genre_counter.extract(out)
        out["n_countries"] = self._country_counter.extract(out)
        return out

    def _apply_domain_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.dropna(subset=["maturity", "seasons"]).copy()
        if self._config.min_duration is not None:
            cleaned = cleaned[cleaned["seasons"] >= self._config.min_duration]
        if self._config.max_duration is not None:
            cleaned = cleaned[cleaned["seasons"] <= self._config.max_duration]
        return cleaned
