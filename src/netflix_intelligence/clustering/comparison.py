"""Cluster profiling and cross-method agreement comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from netflix_intelligence.domain.models import ClusterProfile, PreparedDataset
from netflix_intelligence.exceptions import PreprocessingError


class ClusterComparator:
    """Builds cluster feature profile tables and compares partitions across methods."""

    @staticmethod
    def build_profile_table(
        dataset: PreparedDataset,
        labels: NDArray[np.int64],
        *,
        decimals: int = 1,
    ) -> tuple[ClusterProfile, ...]:
        """Compute unscaled feature means and counts per cluster ID."""
        if len(labels) != dataset.kept_count:
            raise PreprocessingError(
                "Label array length does not match dataset row count",
                context={"labels_len": len(labels), "kept_count": dataset.kept_count},
            )

        feature_df = pd.DataFrame(
            dataset.features_unscaled,
            columns=list(dataset.feature_names),
        )
        feature_df["_cluster"] = labels
        grouped_means = feature_df.groupby("_cluster").mean().round(decimals)
        sizes = feature_df.groupby("_cluster").size()

        profiles: list[ClusterProfile] = []
        for cluster_id in sorted(grouped_means.index.tolist()):
            row = grouped_means.loc[cluster_id]
            feature_means = {col: float(row[col]) for col in dataset.feature_names}
            profiles.append(
                ClusterProfile(
                    cluster_id=int(cluster_id),
                    size=int(sizes.loc[cluster_id]),
                    feature_means=feature_means,
                )
            )
        return tuple(profiles)

    @staticmethod
    def cross_tabulate(
        row_labels: NDArray[np.int64],
        col_labels: NDArray[np.int64],
        *,
        row_name: str = "kmeans",
        col_name: str = "ward",
    ) -> pd.DataFrame:
        """Compute contingency table comparing two clusterings of identical length."""
        if len(row_labels) != len(col_labels):
            raise PreprocessingError(
                "Cannot cross-tabulate label arrays of different lengths",
                context={"row_len": len(row_labels), "col_len": len(col_labels)},
            )
        return pd.crosstab(
            pd.Series(row_labels, name=row_name),
            pd.Series(col_labels, name=col_name),
        )

    @staticmethod
    def purity_score(cross_table: pd.DataFrame) -> float:
        """Return fraction of items in each row's dominant column (0.0..1.0)."""
        total = int(cross_table.to_numpy().sum())
        if total == 0:
            return 0.0
        row_max_sum = int(cross_table.max(axis=1).sum())
        return float(row_max_sum / total)
