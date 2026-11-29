"""Integration tests verifying exact parity with pinned TV Show & Movie specifications."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from netflix_intelligence.config.settings import PipelineConfig
from netflix_intelligence.pipelines.clustering_pipeline import ClusteringPipeline

TV_REFERENCE_BY_K = {
    3: {
        "kmeans_sizes": (1602, 643, 163),
        "sample_cut_sizes": (24, 11, 5),
        "ward_sizes": (1167, 1009, 232),
        "ablation_sizes": (1614, 629, 165),
    },
    4: {
        "kmeans_sizes": (1586, 596, 160, 66),
        "sample_cut_sizes": (19, 11, 5, 5),
        "ward_sizes": (1167, 1009, 167, 65),
        "ablation_sizes": (1594, 593, 162, 59),
    },
    5: {
        "kmeans_sizes": (1060, 603, 530, 149, 66),
        "sample_cut_sizes": (19, 10, 5, 5, 1),
        "ward_sizes": (1167, 585, 424, 167, 65),
        "ablation_sizes": (1080, 602, 536, 133, 57),
    },
    6: {
        "kmeans_sizes": (1059, 592, 511, 137, 66, 43),
        "sample_cut_sizes": (19, 10, 5, 3, 2, 1),
        "ward_sizes": (1167, 585, 424, 140, 65, 27),
        "ablation_sizes": (602, 594, 536, 487, 133, 56),
    },
}


@pytest.mark.parametrize("k", [3, 4, 5, 6])
def test_tv_show_pipeline_matches_pinned_reference_bands(k: int) -> None:
    base_cfg = PipelineConfig.from_yaml(Path("configs/tv_shows_default.yaml"))
    cfg = replace(base_cfg, clustering=replace(base_cfg.clustering, n_clusters=k))

    report, dataset = ClusteringPipeline(cfg).run(ablation_drop_feature="n_countries")

    # Task 1 pinned references
    assert report.raw_count == 2410
    assert report.kept_count == 2408
    assert float(dataset.metadata["seasons"].median()) == 1.0
    assert float(dataset.metadata["seasons"].max()) == 16.0
    assert report.unscaled_sizes == (1785, 518, 95, 10)
    assert dataset.is_standardized is True

    # Task 2 elbow pinned references (±1 tolerance)
    expected_elbow = [12040, 9427, 7980, 6553, 5586, 4679, 4260, 3936]
    actual_elbow = [round(report.elbow_inertias[i]) for i in range(1, 9)]
    for actual, expected in zip(actual_elbow, expected_elbow, strict=True):
        assert abs(actual - expected) <= 1

    # Task 3 dendrogram height pinned reference (9.38 ± 0.02)
    assert report.dendrogram is not None
    assert abs(report.dendrogram.last_join_height - 9.38) <= 0.02

    # Reference by k (Tasks 2, 3, 4)
    ref = TV_REFERENCE_BY_K[k]
    assert report.kmeans_sizes == ref["kmeans_sizes"]
    assert report.dendrogram.cut_sizes == ref["sample_cut_sizes"]
    assert report.ward_sizes == ref["ward_sizes"]
    assert report.ablation_sizes == ref["ablation_sizes"]


def test_movie_pipeline_end_to_end() -> None:
    cfg = PipelineConfig.from_yaml(Path("configs/movies_default.yaml"))
    report, dataset = ClusteringPipeline(cfg).run()

    assert report.raw_count == 5377
    assert report.kept_count == 5225
    assert dataset.is_standardized is True
    assert sum(report.kmeans_sizes) == 5225
    assert sum(report.ward_sizes) == 5225
    assert len(report.profiles) == 5
