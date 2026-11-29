"""Unit tests for K-Means, Ward hierarchical clustering, and ClusterComparator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from netflix_intelligence.clustering.base import relabel_by_size
from netflix_intelligence.clustering.comparison import ClusterComparator
from netflix_intelligence.clustering.hierarchical import WardHierarchicalClusterer
from netflix_intelligence.clustering.kmeans import ElbowAnalyzer, KMeansClusterer
from netflix_intelligence.domain.enums import LinkageMethod
from netflix_intelligence.exceptions import ClusteringConfigError, ModelNotFittedError
from netflix_intelligence.preprocessing.tv_preprocessor import TVShowPreprocessor


def test_relabel_by_size_orders_largest_first() -> None:
    raw = np.array([2, 2, 0, 1, 1, 1], dtype=np.int64)
    ordered = relabel_by_size(raw)
    # 1 appears 3x -> 0; 2 appears 2x -> 1; 0 appears 1x -> 2
    assert ordered.tolist() == [1, 1, 2, 0, 0, 0]


def test_kmeans_clusterer_fit_predict_and_guards() -> None:
    km = KMeansClusterer(n_clusters=2, n_init=10, random_state=42)
    with pytest.raises(ModelNotFittedError):
        _ = km.labels_
    with pytest.raises(ModelNotFittedError):
        km.predict(np.array([[0.0, 0.0]]))

    x = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.1],
            [0.2, 0.0],
            [10.0, 10.0],
            [10.1, 10.2],
        ],
        dtype=np.float64,
    )
    labels = km.fit_predict(x)
    assert km.group_sizes_ == (3, 2)
    assert labels[:3].tolist() == [0, 0, 0]
    assert labels[3:].tolist() == [1, 1]

    preds = km.predict(np.array([[0.05, 0.05], [9.9, 10.1]], dtype=np.float64))
    assert preds.tolist() == [0, 1]
    assert km.cluster_centers_.shape == (2, 2)


def test_elbow_and_ward_and_comparator() -> None:
    rng = np.random.default_rng(42)
    c0 = rng.normal(0.0, 0.1, size=(15, 3))
    c1 = rng.normal(5.0, 0.1, size=(10, 3))
    x = np.vstack([c0, c1])

    inertias = ElbowAnalyzer(n_init=10, random_state=42).evaluate(x, min_k=1, max_k=4)
    assert list(inertias.keys()) == [1, 2, 3, 4]
    assert inertias[1] > inertias[2] > inertias[3]

    ward = WardHierarchicalClusterer(n_clusters=2, linkage_method=LinkageMethod.WARD)
    ward_labels = ward.fit_predict(x)
    assert ward.group_sizes_ == (15, 10)

    km = KMeansClusterer(n_clusters=2, n_init=10, random_state=42)
    km_labels = km.fit_predict(x)

    ct = ClusterComparator.cross_tabulate(km_labels, ward_labels)
    assert ClusterComparator.purity_score(ct) == pytest.approx(1.0)


def test_build_sample_dendrogram_errors() -> None:
    df = pd.DataFrame([
        {
            "type": "TV Show",
            "title": f"Show {i}",
            "release_year": 2020 - (i % 5),
            "rating": "TV-MA",
            "duration": f"{(i % 3) + 1} Seasons",
            "listed_in": "TV Dramas",
            "country": "United States",
        }
        for i in range(10)
    ])
    ds = TVShowPreprocessor().prepare(
        df, feature_names=("seasons", "release_year", "maturity", "n_genres", "n_countries")
    )
    with pytest.raises(ClusteringConfigError):
        WardHierarchicalClusterer.build_sample_dendrogram(ds, sample_size=20, cut_k=2)

    dendro = WardHierarchicalClusterer.build_sample_dendrogram(ds, sample_size=6, cut_k=2)
    assert sum(dendro.cut_sizes) == 6
    assert dendro.last_join_height > 0.0
