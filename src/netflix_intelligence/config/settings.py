"""Strongly typed configuration dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from netflix_intelligence.domain.enums import LinkageMethod, MediaType
from netflix_intelligence.exceptions import ConfigurationError


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration governing data filtering and feature extraction."""

    min_duration: float | None = None
    max_duration: float | None = None
    reference_year: int = 2021
    strict_comma_count: bool = True
    default_missing_country_count: int = 1

    def __post_init__(self) -> None:
        if (
            self.min_duration is not None
            and self.max_duration is not None
            and self.min_duration > self.max_duration
        ):
            raise ConfigurationError(
                "min_duration cannot exceed max_duration",
                context={"min_duration": self.min_duration, "max_duration": self.max_duration},
            )
        if self.default_missing_country_count < 0:
            raise ConfigurationError(
                "default_missing_country_count must be non-negative",
                context={"value": self.default_missing_country_count},
            )


@dataclass(frozen=True)
class ClusteringConfig:
    """Hyperparameters for K-Means, elbow analysis, and Ward clustering."""

    n_clusters: int = 4
    unscaled_n_clusters: int = 4
    n_init: int = 10
    elbow_min_k: int = 1
    elbow_max_k: int = 8
    linkage_method: LinkageMethod = LinkageMethod.WARD
    sample_size: int = 40
    sample_cut_k: int = 4

    def __post_init__(self) -> None:
        if self.n_clusters < 2:
            raise ConfigurationError(
                "n_clusters must be at least 2",
                context={"n_clusters": self.n_clusters},
            )
        if self.unscaled_n_clusters < 2:
            raise ConfigurationError(
                "unscaled_n_clusters must be at least 2",
                context={"unscaled_n_clusters": self.unscaled_n_clusters},
            )
        if self.n_init < 1:
            raise ConfigurationError("n_init must be >= 1", context={"n_init": self.n_init})
        if self.elbow_min_k < 1 or self.elbow_max_k < self.elbow_min_k:
            raise ConfigurationError(
                "Invalid elbow k range",
                context={"elbow_min_k": self.elbow_min_k, "elbow_max_k": self.elbow_max_k},
            )
        if self.sample_size < 2 or self.sample_cut_k < 1:
            raise ConfigurationError(
                "Invalid subsample dendrogram parameters",
                context={"sample_size": self.sample_size, "sample_cut_k": self.sample_cut_k},
            )


@dataclass(frozen=True)
class PostHocConfig:
    """Settings for post-clustering genre tag profiling."""

    highlight_tag: str = "Kids' TV"
    top_n_tags: int = 3

    def __post_init__(self) -> None:
        if self.top_n_tags < 1:
            raise ConfigurationError(
                "top_n_tags must be >= 1",
                context={"top_n_tags": self.top_n_tags},
            )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration object injected into ClusteringPipeline."""

    media_type: MediaType
    data_path: Path
    features: tuple[str, ...]
    random_state: int = 42
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    post_hoc: PostHocConfig = field(default_factory=PostHocConfig)

    def __post_init__(self) -> None:
        if not self.features:
            raise ConfigurationError("features tuple cannot be empty")

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        """Load and validate a PipelineConfig from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise ConfigurationError(
                "Configuration YAML file not found",
                context={"path": str(yaml_path)},
            )
        try:
            with yaml_path.open("r", encoding="utf-8") as handle:
                raw: dict[str, Any] = yaml.safe_load(handle) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                "Failed to parse configuration YAML",
                context={"path": str(yaml_path), "error": str(exc)},
            ) from exc

        try:
            media_type = MediaType(str(raw["media_type"]).strip().lower())
            data_path = Path(raw["data_path"])
            features = tuple(str(f) for f in raw["features"])
            random_state = int(raw.get("random_state", 42))

            prep_raw = raw.get("preprocessing", {}) or {}
            preprocessing = PreprocessingConfig(
                min_duration=(
                    float(prep_raw["min_duration"])
                    if prep_raw.get("min_duration") is not None
                    else None
                ),
                max_duration=(
                    float(prep_raw["max_duration"])
                    if prep_raw.get("max_duration") is not None
                    else None
                ),
                reference_year=int(prep_raw.get("reference_year", 2021)),
                strict_comma_count=bool(prep_raw.get("strict_comma_count", True)),
                default_missing_country_count=int(
                    prep_raw.get("default_missing_country_count", 1)
                ),
            )

            clust_raw = raw.get("clustering", {}) or {}
            clustering = ClusteringConfig(
                n_clusters=int(clust_raw.get("n_clusters", 4)),
                unscaled_n_clusters=int(clust_raw.get("unscaled_n_clusters", 4)),
                n_init=int(clust_raw.get("n_init", 10)),
                elbow_min_k=int(clust_raw.get("elbow_min_k", 1)),
                elbow_max_k=int(clust_raw.get("elbow_max_k", 8)),
                linkage_method=LinkageMethod(str(clust_raw.get("linkage_method", "ward")).lower()),
                sample_size=int(clust_raw.get("sample_size", 40)),
                sample_cut_k=int(clust_raw.get("sample_cut_k", 4)),
            )

            post_raw = raw.get("post_hoc", {}) or {}
            post_hoc = PostHocConfig(
                highlight_tag=str(post_raw.get("highlight_tag", "Kids' TV")),
                top_n_tags=int(post_raw.get("top_n_tags", 3)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(
                "Invalid configuration fields in YAML",
                context={"path": str(yaml_path), "error": str(exc)},
            ) from exc

        return cls(
            media_type=media_type,
            data_path=data_path,
            features=features,
            random_state=random_state,
            preprocessing=preprocessing,
            clustering=clustering,
            post_hoc=post_hoc,
        )
