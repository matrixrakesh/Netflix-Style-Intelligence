"""Unit tests for preprocessing transformers, FeatureScaler, and media preprocessors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from netflix_intelligence.config.settings import PreprocessingConfig
from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.exceptions import (
    ModelNotFittedError,
    PreprocessingError,
    SchemaValidationError,
)
from netflix_intelligence.preprocessing.movie_preprocessor import MoviePreprocessor
from netflix_intelligence.preprocessing.scaler import FeatureScaler
from netflix_intelligence.preprocessing.transformers import (
    CommaListCounter,
    DurationParser,
    MaturityMapper,
)
from netflix_intelligence.preprocessing.tv_preprocessor import TVShowPreprocessor


def test_transformers_handle_normal_and_edge_cases(sample_catalogue_df: pd.DataFrame) -> None:
    maturity = MaturityMapper().extract(sample_catalogue_df)
    assert maturity.iloc[0] == 3.0  # TV-MA
    assert maturity.iloc[1] == 0.0  # TV-Y7
    assert pd.isna(maturity.iloc[2])  # None rating

    durations = DurationParser().extract(sample_catalogue_df)
    assert durations.iloc[0] == 3.0
    assert durations.iloc[3] == 25.0

    # Strict comma counting vs clean token splitting on trailing comma
    strict_counter = CommaListCounter(
        source_col="country", target_col="n_countries", missing_default=1, strict_comma_count=True
    )
    clean_counter = CommaListCounter(
        source_col="country", target_col="n_countries", missing_default=1, strict_comma_count=False
    )
    strict_vals = strict_counter.extract(sample_catalogue_df)
    clean_vals = clean_counter.extract(sample_catalogue_df)
    assert strict_vals.iloc[1] == 1  # None -> default 1
    assert strict_vals.iloc[4] == 3  # "France, Belgium," has 2 commas -> 3
    assert clean_vals.iloc[4] == 2   # "France, Belgium," has 2 non-empty tokens


def test_feature_scaler_guards_and_fit_transform() -> None:
    scaler = FeatureScaler()
    with pytest.raises(ModelNotFittedError):
        scaler.transform(np.array([[1.0, 2.0]]))

    with pytest.raises(PreprocessingError):
        scaler.fit_transform(np.array([1.0, 2.0]), feature_names=("a", "b"))

    with pytest.raises(PreprocessingError):
        scaler.fit_transform(np.array([[1.0, np.nan]]), feature_names=("a", "b"))

    matrix = np.array([[10.0, 1.0], [20.0, 3.0], [30.0, 5.0]], dtype=np.float64)
    scaled = scaler.fit_transform(matrix, feature_names=("x", "y"))
    assert np.allclose(scaled.mean(axis=0), 0.0)
    assert np.allclose(scaled.std(axis=0), 1.0)
    assert scaler.feature_names == ("x", "y")


def test_movie_and_tv_preprocessors(sample_catalogue_df: pd.DataFrame) -> None:
    tv_prep = TVShowPreprocessor()
    tv_ds = tv_prep.prepare(
        sample_catalogue_df,
        feature_names=("seasons", "release_year", "maturity", "n_genres", "n_countries"),
    )
    assert tv_ds.media_type is MediaType.TV_SHOW
    assert tv_ds.raw_count == 3
    assert tv_ds.kept_count == 2
    assert tv_ds.is_standardized

    movie_prep = MoviePreprocessor(PreprocessingConfig(min_duration=40.0, max_duration=240.0))
    movie_ds = movie_prep.prepare(
        sample_catalogue_df,
        feature_names=("minutes", "release_year", "maturity", "n_genres"),
    )
    assert movie_ds.media_type is MediaType.MOVIE
    assert movie_ds.raw_count == 3
    assert movie_ds.kept_count == 2  # excludes 25 min movie
    assert movie_ds.is_standardized


def test_preprocessor_error_conditions(sample_catalogue_df: pd.DataFrame) -> None:
    tv_prep = TVShowPreprocessor()
    with pytest.raises(SchemaValidationError):
        tv_prep.prepare(pd.DataFrame(), feature_names=("seasons",))

    with pytest.raises(SchemaValidationError):
        tv_prep.prepare(sample_catalogue_df, feature_names=("non_existent_feature",))
