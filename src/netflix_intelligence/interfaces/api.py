"""FastAPI inference and catalogue intelligence service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from netflix_intelligence.config.settings import PipelineConfig
from netflix_intelligence.domain.models import PipelineReport, PreparedDataset
from netflix_intelligence.evaluation.fact_auditor import ClaimNumberAuditor, FactSheetBuilder
from netflix_intelligence.pipelines.clustering_pipeline import ClusteringPipeline
from netflix_intelligence.preprocessing.scaler import FeatureScaler


class PredictRequest(BaseModel):
    """Numeric feature payload for assigning a new title to a fitted cluster."""

    features: dict[str, float] = Field(..., description="Feature name to numeric value map.")


class PredictResponse(BaseModel):
    """Cluster assignment response."""

    cluster_id: int
    cluster_size: int
    feature_means: dict[str, float]


class AuditClaimsRequest(BaseModel):
    """Text sentences to verify against pipeline numeric facts."""

    sentences: list[str] = Field(..., min_length=1)


class AuditClaimsResponse(BaseModel):
    """Numeric grounding check results."""

    facts: dict[str, float | int]
    results: list[dict[str, Any]]


class CatalogueInferenceService:
    """Encapsulates fitted clustering pipeline state for low-latency API requests."""

    def __init__(self, config: PipelineConfig) -> None:
        self._config = config
        self._pipeline = ClusteringPipeline(config)
        self._report: PipelineReport | None = None
        self._dataset: PreparedDataset | None = None
        self._scaler = FeatureScaler()
        self._auditor = ClaimNumberAuditor()

    def ensure_ready(self) -> tuple[PipelineReport, PreparedDataset]:
        """Train or return cached pipeline artifacts."""
        if self._report is None or self._dataset is None:
            report, dataset = self._pipeline.run()
            self._scaler.fit_transform(
                dataset.features_unscaled,
                feature_names=dataset.feature_names,
            )
            self._report = report
            self._dataset = dataset
        return self._report, self._dataset

    def predict(self, feature_values: dict[str, float]) -> PredictResponse:
        """Scale incoming features and assign nearest K-Means cluster."""
        report, dataset = self.ensure_ready()
        kmeans = self._pipeline.fitted_kmeans
        if kmeans is None:
            raise HTTPException(status_code=500, detail="KMeans model is not fitted")

        missing = [f for f in dataset.feature_names if f not in feature_values]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required features: {missing}",
            )

        row = np.array(
            [[float(feature_values[name]) for name in dataset.feature_names]],
            dtype=np.float64,
        )
        if not np.isfinite(row).all():
            raise HTTPException(status_code=422, detail="Feature values must be finite numbers")

        scaled = self._scaler.transform(row)
        cluster_id = int(kmeans.predict(scaled)[0])
        profile = next(p for p in report.profiles if p.cluster_id == cluster_id)
        return PredictResponse(
            cluster_id=cluster_id,
            cluster_size=profile.size,
            feature_means=profile.feature_means,
        )

    def audit_claims(self, sentences: list[str]) -> AuditClaimsResponse:
        """Audit narrative sentences against verified facts from the fitted report."""
        report, _ = self.ensure_ready()
        facts = FactSheetBuilder.build_facts(report)
        results = self._auditor.audit_sentences(sentences, facts)
        return AuditClaimsResponse(
            facts=facts,
            results=[
                {
                    "sentence": r.sentence,
                    "is_numerically_grounded": r.is_numerically_grounded,
                    "unsupported_tokens": list(r.unsupported_tokens),
                }
                for r in results
            ],
        )


def create_app(config_path: str | Path = "configs/tv_shows_default.yaml") -> FastAPI:
    """FastAPI application factory."""
    config = PipelineConfig.from_yaml(config_path)
    service = CatalogueInferenceService(config)

    app = FastAPI(
        title="Netflix-Style Intelligence API",
        version="0.1.0",
        description="OOP unsupervised clustering and claim-auditing API.",
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "media_type": config.media_type.value}

    @app.get("/clusters/profiles")
    def get_profiles() -> dict[str, Any]:
        report, _ = service.ensure_ready()
        return {
            "media_type": report.media_type.value,
            "chosen_k": report.chosen_k,
            "kept_count": report.kept_count,
            "profiles": [
                {
                    "cluster_id": p.cluster_id,
                    "size": p.size,
                    "feature_means": p.feature_means,
                    "highlight_tag_pct": p.highlight_tag_pct,
                    "top_tags": [{"tag": t, "share": s} for t, s in p.top_tags],
                }
                for p in report.profiles
            ],
        }

    @app.get("/clusters/metrics")
    def get_metrics() -> dict[str, Any]:
        report, _ = service.ensure_ready()
        return {
            "elbow_inertias": {str(k): round(v, 2) for k, v in report.elbow_inertias.items()},
            "kmeans_sizes": list(report.kmeans_sizes),
            "ward_sizes": list(report.ward_sizes),
            "last_join_height": (
                round(report.dendrogram.last_join_height, 4) if report.dendrogram else None
            ),
            "cross_table": report.cross_table.to_numpy().tolist(),
            "extra_metrics": report.extra_metrics,
        }

    @app.post("/clusters/predict", response_model=PredictResponse)
    def predict_cluster(payload: PredictRequest) -> PredictResponse:
        return service.predict(payload.features)

    @app.post("/audit/claims", response_model=AuditClaimsResponse)
    def audit_claims(payload: AuditClaimsRequest) -> AuditClaimsResponse:
        return service.audit_claims(payload.sentences)

    return app
