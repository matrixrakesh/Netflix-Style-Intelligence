"""Abstract clustering interfaces and canonical size-based relabeling."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from netflix_intelligence.exceptions import ClusteringConfigError, ModelNotFittedError


def relabel_by_size(labels: NDArray[np.int64] | pd.Series) -> NDArray[np.int64]:
    """Renumber cluster IDs from largest cluster (0) to smallest (k - 1)."""
    series = pd.Series(labels)
    order = series.value_counts().index
    mapping = {old: new for new, old in enumerate(order)}
    return np.asarray(series.map(mapping).to_numpy(), dtype=np.int64)


def compute_group_sizes(labels: NDArray[np.int64]) -> tuple[int, ...]:
    """Return cluster sizes sorted descending (largest first)."""
    counts = pd.Series(labels).value_counts().sort_values(ascending=False)
    return tuple(int(v) for v in counts.to_list())


class BaseClusterer(ABC):
    """Abstract base class for unsupervised clustering algorithms."""

    def __init__(self, *, n_clusters: int) -> None:
        if n_clusters < 2:
            raise ClusteringConfigError(
                "n_clusters must be at least 2",
                context={"n_clusters": n_clusters},
            )
        self._n_clusters = n_clusters
        self._labels: NDArray[np.int64] | None = None

    @property
    @abstractmethod
    def algorithm_name(self) -> str:
        """Human-readable name of the clustering algorithm."""

    @property
    def n_clusters(self) -> int:
        """Configured target number of clusters."""
        return self._n_clusters

    @property
    def is_fitted(self) -> bool:
        """Return True after fit_predict succeeds."""
        return self._labels is not None

    @property
    def labels_(self) -> NDArray[np.int64]:
        """Size-ordered cluster assignments from the last fit."""
        if self._labels is None:
            raise ModelNotFittedError(
                f"{self.algorithm_name} must be fitted before accessing labels_"
            )
        return self._labels

    @property
    def group_sizes_(self) -> tuple[int, ...]:
        """Sizes of fitted clusters ordered from largest to smallest."""
        return compute_group_sizes(self.labels_)

    def _validate_input(self, matrix: NDArray[np.float64]) -> None:
        if matrix.ndim != 2:
            raise ClusteringConfigError(
                "Clustering input matrix must be 2-dimensional",
                context={"ndim": matrix.ndim},
            )
        if matrix.shape[0] < self._n_clusters:
            raise ClusteringConfigError(
                "Sample count must be >= n_clusters",
                context={"n_samples": matrix.shape[0], "n_clusters": self._n_clusters},
            )
        if not np.isfinite(matrix).all():
            raise ClusteringConfigError("Clustering input matrix contains NaN or infinite values")

    @abstractmethod
    def fit_predict(self, matrix: NDArray[np.float64]) -> NDArray[np.int64]:
        """Fit the clustering model on matrix and return size-ordered cluster IDs."""


class PredictableClusterer(BaseClusterer):
    """Interface segregation subclass for inductive clusterers supporting predict()."""

    @abstractmethod
    def predict(self, matrix: NDArray[np.float64]) -> NDArray[np.int64]:
        """Assign cluster IDs (in fitted size-ordered numbering) to new feature rows."""

    @property
    @abstractmethod
    def cluster_centers_(self) -> NDArray[np.float64]:
        """Cluster centroids ordered consistently with size-ordered cluster IDs."""
