"""Immutable domain entities and result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from netflix_intelligence.domain.enums import MediaType


@dataclass(frozen=True)
class PreparedDataset:
    """Encapsulates aligned metadata DataFrame and extracted feature matrix."""

    media_type: MediaType
    raw_count: int
    metadata: pd.DataFrame
    feature_names: tuple[str, ...]
    features_unscaled: NDArray[np.float64]
    features_scaled: NDArray[np.float64]
    scaler_means: NDArray[np.float64]
    scaler_stds: NDArray[np.float64]

    @property
    def kept_count(self) -> int:
        """Number of records retained after preprocessing."""
        return len(self.metadata)

    @property
    def is_standardized(self) -> bool:
        """Verify scaled feature matrix has ~0 column means and ~1 column stds."""
        means_ok = bool(np.allclose(self.features_scaled.mean(axis=0), 0.0, atol=1e-6))
        stds_ok = bool(np.allclose(self.features_scaled.std(axis=0), 1.0, atol=1e-6))
        return means_ok and stds_ok


@dataclass(frozen=True)
class DendrogramResult:
    """Outputs of hierarchical subsample linkage and tree-cutting."""

    sample_indices: NDArray[np.int64]
    sample_titles: tuple[str, ...]
    linkage_matrix: NDArray[np.float64]
    last_join_height: float
    cut_labels: NDArray[np.int64]
    cut_sizes: tuple[int, ...]


@dataclass(frozen=True)
class ClusterProfile:
    """Descriptive feature centroid profile for a single cluster."""

    cluster_id: int
    size: int
    feature_means: dict[str, float]
    top_tags: tuple[tuple[str, float], ...] = ()
    highlight_tag_pct: float | None = None


@dataclass(frozen=True)
class AuditSentenceResult:
    """Result of checking numeric grounding of a single narrative claim."""

    sentence: str
    unsupported_tokens: tuple[str, ...]

    @property
    def is_numerically_grounded(self) -> bool:
        """Return True when all extracted numeric tokens match verified facts."""
        return len(self.unsupported_tokens) == 0


@dataclass(frozen=True)
class PipelineReport:
    """Structured summary of an end-to-end clustering pipeline execution."""

    media_type: MediaType
    raw_count: int
    kept_count: int
    feature_names: tuple[str, ...]
    chosen_k: int
    unscaled_sizes: tuple[int, ...]
    elbow_inertias: dict[int, float]
    kmeans_sizes: tuple[int, ...]
    ward_sizes: tuple[int, ...]
    profiles: tuple[ClusterProfile, ...]
    cross_table: pd.DataFrame
    dendrogram: DendrogramResult | None = None
    ablation_sizes: tuple[int, ...] | None = None
    extra_metrics: dict[str, Any] = field(default_factory=dict)
