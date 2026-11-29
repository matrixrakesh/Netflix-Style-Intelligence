"""Unit and contract tests for FastAPI service and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from netflix_intelligence.interfaces.api import create_app
from netflix_intelligence.interfaces.cli import main as cli_main


def test_fastapi_endpoints(canonical_csv_path: Path) -> None:
    app = create_app(Path("configs/tv_shows_default.yaml"))
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["media_type"] == "tv_show"

    profiles_resp = client.get("/clusters/profiles")
    assert profiles_resp.status_code == 200
    body = profiles_resp.json()
    assert body["kept_count"] == 2408
    assert len(body["profiles"]) == 4

    metrics_resp = client.get("/clusters/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["kmeans_sizes"] == [1586, 596, 160, 66]

    pred_resp = client.post(
        "/clusters/predict",
        json={
            "features": {
                "seasons": 1.0,
                "release_year": 2020.0,
                "maturity": 3.0,
                "n_genres": 2.0,
                "n_countries": 1.0,
            }
        },
    )
    assert pred_resp.status_code == 200
    assert 0 <= pred_resp.json()["cluster_id"] < 4

    bad_pred = client.post("/clusters/predict", json={"features": {"seasons": 1.0}})
    assert bad_pred.status_code == 422

    audit_resp = client.post(
        "/audit/claims",
        json={"sentences": ["We clustered 2,408 shows into 4 groups.", "Only 9999 failed."]},
    )
    assert audit_resp.status_code == 200
    results = audit_resp.json()["results"]
    assert results[0]["is_numerically_grounded"] is True
    assert results[1]["is_numerically_grounded"] is False


def test_cli_execution_writes_report_and_plots(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    exit_code = cli_main([
        "run",
        "--config",
        "configs/tv_shows_default.yaml",
        "--k",
        "4",
        "--ablate",
        "n_countries",
        "--output-dir",
        str(out_dir),
    ])
    assert exit_code == 0
    report_file = out_dir / "report.json"
    assert report_file.exists()
    data = json.loads(report_file.read_text(encoding="utf-8"))
    assert data["kmeans_sizes"] == [1586, 596, 160, 66]
    assert data["ablation_sizes"] == [1594, 593, 162, 59]
    assert (out_dir / "elbow.png").exists()
    assert (out_dir / "dendrogram.png").exists()
    assert (out_dir / "cluster_sizes.png").exists()
