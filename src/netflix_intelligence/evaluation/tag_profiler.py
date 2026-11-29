"""Post-hoc genre tag analysis strictly separated from cluster formation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from netflix_intelligence.domain.models import ClusterProfile
from netflix_intelligence.exceptions import PreprocessingError, SchemaValidationError


class TagProfiler:
    """Computes post-clustering genre tag distributions for cluster interpretation."""

    def __init__(self, *, tag_column: str = "listed_in", separator: str = ",") -> None:
        self._tag_column = tag_column
        self._separator = separator

    def compute_tag_shares(
        self,
        metadata: pd.DataFrame,
        labels: NDArray[np.int64],
    ) -> pd.DataFrame:
        """Compute share (0.0..1.0) of titles per cluster carrying each genre tag."""
        if self._tag_column not in metadata.columns:
            raise SchemaValidationError(
                "Metadata missing genre tag column",
                context={"column": self._tag_column},
            )
        if len(metadata) != len(labels):
            raise PreprocessingError(
                "Metadata row count does not match labels length",
                context={"metadata_rows": len(metadata), "labels_len": len(labels)},
            )

        work = pd.DataFrame({
            "_cluster": labels,
            "_raw_tags": metadata[self._tag_column].fillna("").astype(str),
        })
        work["_tag_list"] = work["_raw_tags"].apply(
            lambda s: [part.strip() for part in s.split(self._separator) if part.strip()]
        )
        exploded = work.explode("_tag_list").dropna(subset=["_tag_list"])
        exploded = exploded[exploded["_tag_list"] != ""]

        cluster_sizes = work.groupby("_cluster").size()
        if exploded.empty:
            return pd.DataFrame(index=cluster_sizes.index)

        counts = exploded.groupby(["_cluster", "_tag_list"]).size().unstack(fill_value=0)
        shares = counts.div(cluster_sizes, axis=0)
        return shares

    def compute_substring_tag_pct(
        self,
        metadata: pd.DataFrame,
        labels: NDArray[np.int64],
        *,
        tag_substring: str,
        decimals: int = 1,
    ) -> dict[int, float]:
        """Compute percentage (0.0..100.0) per cluster containing a tag substring."""
        if self._tag_column not in metadata.columns:
            raise SchemaValidationError(
                "Metadata missing genre tag column",
                context={"column": self._tag_column},
            )
        if len(metadata) != len(labels):
            raise PreprocessingError(
                "Metadata row count does not match labels length",
                context={"metadata_rows": len(metadata), "labels_len": len(labels)},
            )

        has_tag = (
            metadata[self._tag_column]
            .fillna("")
            .astype(str)
            .str.contains(tag_substring, regex=False)
        )
        df = pd.DataFrame({"_cluster": labels, "_has_tag": has_tag.astype(float)})
        pct_series = (df.groupby("_cluster")["_has_tag"].mean() * 100.0).round(decimals)
        return {int(k): float(v) for k, v in pct_series.items()}

    def enrich_profiles(
        self,
        profiles: tuple[ClusterProfile, ...],
        metadata: pd.DataFrame,
        labels: NDArray[np.int64],
        *,
        highlight_tag: str = "Kids' TV",
        top_n: int = 3,
    ) -> tuple[ClusterProfile, ...]:
        """Return ClusterProfile tuples enriched with top tags and highlight tag %."""
        shares = self.compute_tag_shares(metadata, labels)
        highlight_pcts = self.compute_substring_tag_pct(
            metadata, labels, tag_substring=highlight_tag, decimals=1
        )

        enriched: list[ClusterProfile] = []
        for profile in profiles:
            cid = profile.cluster_id
            top_tags: tuple[tuple[str, float], ...] = ()
            if cid in shares.index and not shares.columns.empty:
                top_series = shares.loc[cid].sort_values(ascending=False).head(top_n)
                top_tags = tuple(
                    (str(tag), round(float(val), 4)) for tag, val in top_series.items()
                )

            enriched.append(
                replace(
                    profile,
                    top_tags=top_tags,
                    highlight_tag_pct=highlight_pcts.get(cid, 0.0),
                )
            )
        return tuple(enriched)
