"""Abstract interfaces for feature extraction and catalogue preprocessing."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.config.settings import PreprocessingConfig
from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.domain.models import PreparedDataset
from netflix_intelligence.exceptions import PreprocessingError, SchemaValidationError
from netflix_intelligence.preprocessing.scaler import FeatureScaler

logger = get_logger(__name__)


class FeatureExtractor(ABC):
    """Single-responsibility interface for deriving one numeric feature Series."""

    @property
    @abstractmethod
    def feature_name(self) -> str:
        """Canonical column name produced by this extractor."""

    @abstractmethod
    def extract(self, df: pd.DataFrame) -> pd.Series:
        """Compute the feature column from a catalogue DataFrame."""


class BaseCataloguePreprocessor(ABC):
    """Template-method base class for media-specific catalogue preprocessing."""

    def __init__(
        self,
        config: PreprocessingConfig | None = None,
        scaler: FeatureScaler | None = None,
    ) -> None:
        self._config = config or PreprocessingConfig()
        self._scaler = scaler or FeatureScaler()

    @property
    @abstractmethod
    def media_type(self) -> MediaType:
        """Media category handled by this concrete preprocessor."""

    @abstractmethod
    def _extract_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute media-specific feature columns onto a copy of the filtered DataFrame."""

    @abstractmethod
    def _apply_domain_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply media-specific row filtering and return a clean reset-indexed DataFrame."""

    def prepare(
        self,
        raw_df: pd.DataFrame,
        *,
        feature_names: tuple[str, ...],
    ) -> PreparedDataset:
        """Execute full preprocessing pipeline and return aligned PreparedDataset."""
        if raw_df.empty:
            raise SchemaValidationError("Cannot preprocess an empty catalogue DataFrame")
        if "type" not in raw_df.columns:
            raise SchemaValidationError(
                "Input DataFrame missing required 'type' column",
                context={"columns": list(raw_df.columns)},
            )
        if not feature_names:
            raise PreprocessingError("At least one feature name must be specified")

        filtered = raw_df[raw_df["type"] == self.media_type.csv_label].copy()
        raw_count = len(filtered)
        if raw_count == 0:
            raise PreprocessingError(
                "No rows found matching media type",
                context={"media_type": self.media_type.csv_label},
            )
        filtered = filtered.reset_index(drop=True)

        enriched = self._extract_domain_features(filtered)
        cleaned = self._apply_domain_filters(enriched).reset_index(drop=True)

        if cleaned.empty:
            raise PreprocessingError(
                "All rows were removed during preprocessing filters",
                context={"media_type": self.media_type.csv_label, "raw_count": raw_count},
            )

        missing_features = [col for col in feature_names if col not in cleaned.columns]
        if missing_features:
            raise SchemaValidationError(
                "Requested features were not produced by preprocessor",
                context={"missing_features": missing_features},
            )

        if cleaned[list(feature_names)].isna().any().any():
            na_counts = cleaned[list(feature_names)].isna().sum().to_dict()
            raise PreprocessingError(
                "Feature matrix contains missing values after filtering",
                context={"na_counts": na_counts},
            )

        unscaled = cleaned[list(feature_names)].to_numpy(dtype=np.float64)
        scaled = self._scaler.fit_transform(unscaled, feature_names=feature_names)

        logger.info(
            "Preprocessed catalogue data",
            extra={
                "media_type": self.media_type.value,
                "raw_count": raw_count,
                "kept_count": len(cleaned),
                "dropped_count": raw_count - len(cleaned),
                "features": list(feature_names),
            },
        )

        return PreparedDataset(
            media_type=self.media_type,
            raw_count=raw_count,
            metadata=cleaned,
            feature_names=feature_names,
            features_unscaled=unscaled,
            features_scaled=scaled,
            scaler_means=self._scaler.means_,
            scaler_stds=self._scaler.stds_,
        )
