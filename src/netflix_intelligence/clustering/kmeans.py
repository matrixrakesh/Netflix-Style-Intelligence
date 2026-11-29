"""K-Means clusterer and elbow inertia analyzer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans

from netflix_intelligence.clustering.base import PredictableClusterer, relabel_by_size
from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.exceptions import ClusteringConfigError, ModelNotFittedError

logger = get_logger(__name__)


class KMeansClusterer(PredictableClusterer):
    """Encapsulates scikit-learn KMeans with deterministic size-ordered labels."""

    def __init__(
        self,
        *,
        n_clusters: int,
        n_init: int = 10,
        random_state: int = 42,
    ) -> None:
        super().__init__(n_clusters=n_clusters)
        if n_init < 1:
            raise ClusteringConfigError("n_init must be >= 1", context={"n_init": n_init})
        self._n_init = n_init
        self._random_state = random_state
        self._model = KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        )
        self._raw_to_ordered: dict[int, int] = {}

    @property
    def algorithm_name(self) -> str:
        return "kmeans"

    @property
    def inertia_(self) -> float:
        """Within-cluster sum of squared distances from fitted KMeans model."""
        if not self.is_fitted:
            raise ModelNotFittedError("KMeansClusterer must be fitted before accessing inertia_")
        return float(self._model.inertia_)

    @property
    def cluster_centers_(self) -> NDArray[np.float64]:
        """Cluster centers reordered to match size-ordered cluster labels 0..k-1."""
        if not self.is_fitted:
            raise ModelNotFittedError("KMeansClusterer must be fitted before accessing centers")
        ordered = np.zeros_like(self._model.cluster_centers_, dtype=np.float64)
        for raw_id, ordered_id in self._raw_to_ordered.items():
            ordered[ordered_id] = self._model.cluster_centers_[raw_id]
        return ordered

    def fit_predict(self, matrix: NDArray[np.float64]) -> NDArray[np.int64]:
        """Fit KMeans on matrix and return size-ordered cluster assignments."""
        self._validate_input(matrix)
        raw_labels = self._model.fit_predict(matrix).astype(np.int64)
        ordered_labels = relabel_by_size(raw_labels)

        mapping: dict[int, int] = {}
        for raw_val, ord_val in zip(raw_labels, ordered_labels, strict=True):
            mapping[int(raw_val)] = int(ord_val)
        self._raw_to_ordered = mapping
        self._labels = ordered_labels

        logger.info(
            "Fitted KMeansClusterer",
            extra={
                "n_clusters": self._n_clusters,
                "samples": matrix.shape[0],
                "inertia": round(float(self._model.inertia_), 2),
                "sizes": self.group_sizes_,
            },
        )
        return ordered_labels

    def predict(self, matrix: NDArray[np.float64]) -> NDArray[np.int64]:
        """Predict size-ordered cluster IDs for unseen feature vectors."""
        if not self.is_fitted:
            raise ModelNotFittedError("KMeansClusterer must be fitted before calling predict()")
        if matrix.ndim != 2 or matrix.shape[1] != self._model.cluster_centers_.shape[1]:
            raise ClusteringConfigError(
                "Input matrix dimensions do not match fitted feature space",
                context={
                    "shape": matrix.shape,
                    "expected_features": self._model.cluster_centers_.shape[1],
                },
            )
        if not np.isfinite(matrix).all():
            raise ClusteringConfigError("Prediction input matrix contains NaN or infinite values")

        raw_preds = self._model.predict(matrix)
        return np.array([self._raw_to_ordered[int(r)] for r in raw_preds], dtype=np.int64)


class ElbowAnalyzer:
    """Computes K-Means inertia across a range of candidate cluster counts."""

    def __init__(self, *, n_init: int = 10, random_state: int = 42) -> None:
        if n_init < 1:
            raise ClusteringConfigError("n_init must be >= 1", context={"n_init": n_init})
        self._n_init = n_init
        self._random_state = random_state

    def evaluate(
        self,
        matrix: NDArray[np.float64],
        *,
        min_k: int = 1,
        max_k: int = 8,
    ) -> dict[int, float]:
        """Fit KMeans for each k in [min_k, max_k] and return {k: inertia}."""
        if min_k < 1 or max_k < min_k:
            raise ClusteringConfigError(
                "Invalid elbow k bounds",
                context={"min_k": min_k, "max_k": max_k},
            )
        if matrix.ndim != 2 or matrix.shape[0] < max_k:
            raise ClusteringConfigError(
                "Insufficient rows in matrix for elbow max_k",
                context={"rows": matrix.shape[0], "max_k": max_k},
            )
        if not np.isfinite(matrix).all():
            raise ClusteringConfigError("Elbow input matrix contains NaN or infinite values")

        inertias: dict[int, float] = {}
        for k in range(min_k, max_k + 1):
            model = KMeans(n_clusters=k, n_init=self._n_init, random_state=self._random_state)
            model.fit(matrix)
            inertias[k] = float(model.inertia_)

        logger.info(
            "Completed elbow inertia sweep",
            extra={"min_k": min_k, "max_k": max_k, "k1_inertia": round(inertias[min_k], 1)},
        )
        return inertias
