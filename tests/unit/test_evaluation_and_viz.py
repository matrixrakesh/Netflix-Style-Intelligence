"""Unit tests for TagProfiler, FactSheetBuilder, ClaimNumberAuditor, and Visualizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.domain.models import ClusterProfile, PipelineReport
from netflix_intelligence.evaluation.fact_auditor import ClaimNumberAuditor, FactSheetBuilder
from netflix_intelligence.evaluation.tag_profiler import TagProfiler
from netflix_intelligence.exceptions import AuditError
from netflix_intelligence.visualization.plots import Visualizer


def test_tag_profiler_computes_post_hoc_shares() -> None:
    metadata = pd.DataFrame({
        "listed_in": ["Kids' TV, Comedies", "Kids' TV", "TV Dramas", "Crime TV Shows, TV Dramas"],
    })
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    profiles = (
        ClusterProfile(cluster_id=0, size=2, feature_means={"maturity": 0.0}),
        ClusterProfile(cluster_id=1, size=2, feature_means={"maturity": 3.0}),
    )

    profiler = TagProfiler()
    enriched = profiler.enrich_profiles(
        profiles, metadata, labels, highlight_tag="Kids' TV", top_n=2
    )
    assert enriched[0].highlight_tag_pct == 100.0
    assert enriched[1].highlight_tag_pct == 0.0
    assert enriched[0].top_tags[0] == ("Kids' TV", 1.0)


def test_fact_auditor_detects_unsupported_numbers() -> None:
    report = PipelineReport(
        media_type=MediaType.TV_SHOW,
        raw_count=2410,
        kept_count=2408,
        feature_names=("seasons", "release_year", "maturity", "n_genres", "n_countries"),
        chosen_k=4,
        unscaled_sizes=(1785, 518, 95, 10),
        elbow_inertias={1: 12040.0, 2: 9427.0},
        kmeans_sizes=(1586, 596, 160, 66),
        ward_sizes=(1167, 1009, 167, 65),
        profiles=(
            ClusterProfile(
                cluster_id=0,
                size=1586,
                feature_means={"maturity": 2.4},
                highlight_tag_pct=0.5,
            ),
            ClusterProfile(
                cluster_id=2,
                size=160,
                feature_means={"maturity": 0.2},
                highlight_tag_pct=78.1,
            ),
        ),
        cross_table=pd.DataFrame([[1000, 586], [167, 429]]),
    )
    facts = FactSheetBuilder.build_facts(report)
    assert facts["titles_clustered"] == 2408
    assert facts["lowest_maturity_group_size"] == 160

    auditor = ClaimNumberAuditor()
    ok = auditor.audit_text("We grouped 2,408 TV Show titles into 4 groups.", facts)
    assert ok.is_numerically_grounded

    # Ensure small unsupported number 0.35 (which old 0.5 abs tolerance missed) is flagged
    bad = auditor.audit_text("Around 0.35 of users preferred 999 titles.", facts)
    assert not bad.is_numerically_grounded
    assert "0.35" in bad.unsupported_tokens
    assert "999" in bad.unsupported_tokens

    with pytest.raises(AuditError):
        auditor.audit_text("Test 123", {})


def test_visualizer_writes_plots(tmp_path: Path) -> None:
    profiles = (
        ClusterProfile(cluster_id=0, size=100, feature_means={"seasons": 1.5}),
        ClusterProfile(cluster_id=1, size=50, feature_means={"seasons": 3.0}),
    )
    elbow_path = tmp_path / "elbow.png"
    sizes_path = tmp_path / "sizes.png"

    Visualizer.plot_elbow({1: 500.0, 2: 250.0}, output_path=elbow_path)
    Visualizer.plot_cluster_sizes(profiles, output_path=sizes_path)

    assert elbow_path.exists() and elbow_path.stat().st_size > 0
    assert sizes_path.exists() and sizes_path.stat().st_size > 0
