"""Headless-safe Matplotlib visualizations for clustering diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram

from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.domain.models import ClusterProfile, DendrogramResult

logger = get_logger(__name__)


class Visualizer:
    """Generates elbow curves, Ward dendrograms, and cluster size charts."""

    @staticmethod
    def plot_elbow(
        inertias: Mapping[int, float],
        *,
        output_path: str | Path | None = None,
    ) -> Figure:
        """Render K-Means elbow inertia plot."""
        ks = sorted(inertias.keys())
        vals = [inertias[k] for k in ks]

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(ks, vals, marker="o", linewidth=2)
        ax.set_xticks(ks)
        ax.set_xlabel("Number of groups (k)")
        ax.set_ylabel("Inertia (smaller = tighter)")
        ax.set_title("K-Means Elbow Curve")
        ax.grid(alpha=0.25)
        fig.tight_layout()

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
            logger.info("Saved elbow chart", extra={"path": str(out)})
        return fig

    @staticmethod
    def plot_dendrogram(
        dendrogram_result: DendrogramResult,
        *,
        color_threshold: float | None = None,
        output_path: str | Path | None = None,
    ) -> Figure:
        """Render truncated-title Ward hierarchical dendrogram."""
        labels_short = [title[:24] for title in dendrogram_result.sample_titles]
        fig, ax = plt.subplots(figsize=(12, 6))
        dendrogram(
            dendrogram_result.linkage_matrix,
            labels=labels_short,
            leaf_rotation=90,
            leaf_font_size=9,
            color_threshold=color_threshold,
            ax=ax,
        )
        ax.set_title(f"{len(labels_short)} Sample Titles (Hierarchical Dendrogram)")
        ax.set_ylabel("Join Distance (Ward)")
        fig.tight_layout()

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
            logger.info("Saved dendrogram chart", extra={"path": str(out)})
        return fig

    @staticmethod
    def plot_cluster_sizes(
        profiles: tuple[ClusterProfile, ...],
        *,
        group_names: Mapping[int, str] | None = None,
        output_path: str | Path | None = None,
    ) -> Figure:
        """Render horizontal bar chart of cluster sizes."""
        ordered = sorted(profiles, key=lambda p: p.cluster_id)
        labels = [
            group_names[p.cluster_id]
            if group_names and p.cluster_id in group_names
            else f"Group {p.cluster_id}"
            for p in ordered
        ]
        sizes = [p.size for p in ordered]

        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(labels, sizes)
        ax.invert_yaxis()
        ax.set_xlabel("Number of Titles")
        ax.set_title("Titles per Cluster")
        fig.tight_layout()

        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=150)
            logger.info("Saved cluster size chart", extra={"path": str(out)})
        return fig
