"""End-to-end orchestration pipeline using dependency injection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from netflix_intelligence.clustering.base import compute_group_sizes
from netflix_intelligence.clustering.comparison import ClusterComparator
from netflix_intelligence.clustering.hierarchical import WardHierarchicalClusterer
from netflix_intelligence.clustering.kmeans import ElbowAnalyzer, KMeansClusterer
from netflix_intelligence.config.logging_config import get_logger
from netflix_intelligence.config.settings import PipelineConfig
from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.domain.models import PipelineReport, PreparedDataset
from netflix_intelligence.evaluation.tag_profiler import TagProfiler
from netflix_intelligence.exceptions import ClusteringConfigError
from netflix_intelligence.ingestion.base import DataLoader
from netflix_intelligence.ingestion.csv_loader import CsvCatalogueLoader
from netflix_intelligence.preprocessing.base import BaseCataloguePreprocessor
from netflix_intelligence.preprocessing.movie_preprocessor import MoviePreprocessor
from netflix_intelligence.preprocessing.scaler import FeatureScaler
from netflix_intelligence.preprocessing.tv_preprocessor import TVShowPreprocessor
from netflix_intelligence.visualization.plots import Visualizer

logger = get_logger(__name__)


def _default_preprocessor(config: PipelineConfig) -> BaseCataloguePreprocessor:
    if config.media_type is MediaType.MOVIE:
        return MoviePreprocessor(config=config.preprocessing)
    return TVShowPreprocessor(config=config.preprocessing)


class ClusteringPipeline:
    """Orchestrates ingestion, preprocessing, clustering, comparison, and profiling."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        loader: DataLoader | None = None,
        preprocessor: BaseCataloguePreprocessor | None = None,
        tag_profiler: TagProfiler | None = None,
        visualizer: Visualizer | None = None,
    ) -> None:
        self._config = config
        self._loader = loader or CsvCatalogueLoader(config.data_path)
        self._preprocessor = preprocessor or _default_preprocessor(config)
        self._tag_profiler = tag_profiler or TagProfiler()
        self._visualizer = visualizer or Visualizer()
        self._fitted_kmeans: KMeansClusterer | None = None
        self._fitted_ward: WardHierarchicalClusterer | None = None
        self._last_dataset: PreparedDataset | None = None

    @property
    def fitted_kmeans(self) -> KMeansClusterer | None:
        """Return the last fitted KMeansClusterer instance, if run() has completed."""
        return self._fitted_kmeans

    @property
    def last_dataset(self) -> PreparedDataset | None:
        """Return the last PreparedDataset produced by run()."""
        return self._last_dataset

    def run(
        self,
        *,
        ablation_drop_feature: str | None = None,
        plot_dir: str | Path | None = None,
    ) -> tuple[PipelineReport, PreparedDataset]:
        """Execute full clustering workflow and return report and prepared dataset."""
        cfg = self._config
        raw_df = self._loader.load()
        dataset = self._preprocessor.prepare(raw_df, feature_names=cfg.features)

        unscaled_km = KMeansClusterer(
            n_clusters=cfg.clustering.unscaled_n_clusters,
            n_init=cfg.clustering.n_init,
            random_state=cfg.random_state,
        )
        unscaled_km.fit_predict(dataset.features_unscaled)

        elbow = ElbowAnalyzer(n_init=cfg.clustering.n_init, random_state=cfg.random_state)
        inertias = elbow.evaluate(
            dataset.features_scaled,
            min_k=cfg.clustering.elbow_min_k,
            max_k=cfg.clustering.elbow_max_k,
        )

        kmeans = KMeansClusterer(
            n_clusters=cfg.clustering.n_clusters,
            n_init=cfg.clustering.n_init,
            random_state=cfg.random_state,
        )
        km_labels = kmeans.fit_predict(dataset.features_scaled)

        dendrogram_result = WardHierarchicalClusterer.build_sample_dendrogram(
            dataset,
            sample_size=cfg.clustering.sample_size,
            cut_k=cfg.clustering.n_clusters,
            random_state=cfg.random_state,
            linkage_method=cfg.clustering.linkage_method,
        )

        ward = WardHierarchicalClusterer(
            n_clusters=cfg.clustering.n_clusters,
            linkage_method=cfg.clustering.linkage_method,
        )
        ward_labels = ward.fit_predict(dataset.features_scaled)

        profiles = ClusterComparator.build_profile_table(dataset, km_labels)
        enriched_profiles = self._tag_profiler.enrich_profiles(
            profiles,
            dataset.metadata,
            km_labels,
            highlight_tag=cfg.post_hoc.highlight_tag,
            top_n=cfg.post_hoc.top_n_tags,
        )
        cross_table = ClusterComparator.cross_tabulate(km_labels, ward_labels)
        purity = ClusterComparator.purity_score(cross_table)

        ablation_sizes: tuple[int, ...] | None = None
        if ablation_drop_feature is not None:
            if ablation_drop_feature not in cfg.features:
                raise ClusteringConfigError(
                    "Ablation feature not found in configured features",
                    context={"feature": ablation_drop_feature, "features": cfg.features},
                )
            keep_idx = [i for i, f in enumerate(cfg.features) if f != ablation_drop_feature]
            keep_names = tuple(cfg.features[i] for i in keep_idx)
            ablation_scaler = FeatureScaler()
            ablation_x = ablation_scaler.fit_transform(
                dataset.features_unscaled[:, keep_idx],
                feature_names=keep_names,
            )
            ablation_km = KMeansClusterer(
                n_clusters=cfg.clustering.n_clusters,
                n_init=cfg.clustering.n_init,
                random_state=cfg.random_state,
            )
            ablation_labels = ablation_km.fit_predict(ablation_x)
            ablation_sizes = compute_group_sizes(ablation_labels)

        if plot_dir is not None:
            out_dir = Path(plot_dir)
            self._visualizer.plot_elbow(inertias, output_path=out_dir / "elbow.png")
            self._visualizer.plot_dendrogram(
                dendrogram_result,
                output_path=out_dir / "dendrogram.png",
            )
            self._visualizer.plot_cluster_sizes(
                enriched_profiles,
                output_path=out_dir / "cluster_sizes.png",
            )

        extra_metrics: dict[str, Any] = {
            "purity_score": round(purity, 4),
            "is_standardized": dataset.is_standardized,
        }

        report = PipelineReport(
            media_type=dataset.media_type,
            raw_count=dataset.raw_count,
            kept_count=dataset.kept_count,
            feature_names=dataset.feature_names,
            chosen_k=cfg.clustering.n_clusters,
            unscaled_sizes=unscaled_km.group_sizes_,
            elbow_inertias=inertias,
            kmeans_sizes=kmeans.group_sizes_,
            ward_sizes=ward.group_sizes_,
            profiles=enriched_profiles,
            cross_table=cross_table,
            dendrogram=dendrogram_result,
            ablation_sizes=ablation_sizes,
            extra_metrics=extra_metrics,
        )
        self._fitted_kmeans = kmeans
        self._fitted_ward = ward
        self._last_dataset = dataset

        logger.info(
            "Pipeline execution complete",
            extra={
                "media_type": dataset.media_type.value,
                "chosen_k": cfg.clustering.n_clusters,
                "purity": round(purity, 4),
            },
        )
        return report, dataset
