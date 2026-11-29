"""Agglomerative hierarchical clustering and subsample dendrogram builder."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import AgglomerativeClustering

from netflix_intelligence.clustering.base import BaseClusterer, relabel_by_size
from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.domain.enums import LinkageMethod
from netflix_intelligence.domain.models import DendrogramResult, PreparedDataset
from netflix_intelligence.exceptions import ClusteringConfigError

logger = get_logger(__name__)


class WardHierarchicalClusterer(BaseClusterer):
    """Full-dataset agglomerative clustering with configurable linkage (default Ward)."""

    def __init__(
        self,
        *,
        n_clusters: int,
        linkage_method: LinkageMethod = LinkageMethod.WARD,
    ) -> None:
        super().__init__(n_clusters=n_clusters)
        self._linkage_method = linkage_method
        self._model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method.value,
        )

    @property
    def algorithm_name(self) -> str:
        return f"hierarchical_{self._linkage_method.value}"

    def fit_predict(self, matrix: NDArray[np.float64]) -> NDArray[np.int64]:
        """Fit AgglomerativeClustering and return size-ordered cluster labels."""
        self._validate_input(matrix)
        raw_labels = self._model.fit_predict(matrix).astype(np.int64)
        ordered = relabel_by_size(raw_labels)
        self._labels = ordered

        logger.info(
            "Fitted WardHierarchicalClusterer",
            extra={
                "n_clusters": self._n_clusters,
                "linkage": self._linkage_method.value,
                "samples": matrix.shape[0],
                "sizes": self.group_sizes_,
            },
        )
        return ordered

    @staticmethod
    def build_sample_dendrogram(
        dataset: PreparedDataset,
        *,
        sample_size: int = 40,
        cut_k: int = 4,
        random_state: int = 42,
        linkage_method: LinkageMethod = LinkageMethod.WARD,
    ) -> DendrogramResult:
        """Draw deterministic subsample linkage tree and cut into cut_k clusters."""
        if sample_size < 2 or sample_size > dataset.kept_count:
            raise ClusteringConfigError(
                "Invalid sample_size for dendrogram",
                context={"sample_size": sample_size, "kept_count": dataset.kept_count},
            )
        if cut_k < 1 or cut_k > sample_size:
            raise ClusteringConfigError(
                "Invalid cut_k for dendrogram tree cut",
                context={"cut_k": cut_k, "sample_size": sample_size},
            )

        sample_df = dataset.metadata.sample(sample_size, random_state=random_state)
        sample_indices = sample_df.index.to_numpy(dtype=np.int64)
        sample_matrix = dataset.features_scaled[sample_indices]

        links = np.asarray(linkage(sample_matrix, method=linkage_method.value), dtype=np.float64)
        last_join_height = float(links[-1, 2])
        cut_labels = np.asarray(fcluster(links, cut_k, criterion="maxclust"), dtype=np.int64)
        cut_sizes = tuple(
            int(v)
            for v in pd.Series(cut_labels).value_counts().sort_values(ascending=False).to_list()
        )
        titles = tuple(str(t) for t in sample_df["title"].tolist())

        logger.info(
            "Built subsample dendrogram",
            extra={
                "sample_size": sample_size,
                "cut_k": cut_k,
                "last_join_height": round(last_join_height, 4),
                "cut_sizes": cut_sizes,
            },
        )
        return DendrogramResult(
            sample_indices=sample_indices,
            sample_titles=titles,
            linkage_matrix=links,
            last_join_height=last_join_height,
            cut_labels=cut_labels,
            cut_sizes=cut_sizes,
        )
