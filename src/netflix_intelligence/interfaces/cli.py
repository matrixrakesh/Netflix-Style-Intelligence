"""Command-line interface for running Netflix-Style Intelligence pipelines."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from netflix_intelligence.config.logging_config import configure_logging
from netflix_intelligence.config.settings import PipelineConfig
from netflix_intelligence.domain.models import PipelineReport
from netflix_intelligence.pipelines.clustering_pipeline import ClusteringPipeline


def report_to_dict(report: PipelineReport) -> dict[str, Any]:
    """Serialize a PipelineReport into a JSON-compatible dictionary."""
    return {
        "media_type": report.media_type.value,
        "raw_count": report.raw_count,
        "kept_count": report.kept_count,
        "feature_names": list(report.feature_names),
        "chosen_k": report.chosen_k,
        "unscaled_sizes": list(report.unscaled_sizes),
        "elbow_inertias_rounded": {k: round(v) for k, v in report.elbow_inertias.items()},
        "kmeans_sizes": list(report.kmeans_sizes),
        "ward_sizes": list(report.ward_sizes),
        "sample_cut_sizes": list(report.dendrogram.cut_sizes) if report.dendrogram else None,
        "last_join_height": (
            round(report.dendrogram.last_join_height, 2) if report.dendrogram else None
        ),
        "cross_table": report.cross_table.to_numpy().tolist(),
        "ablation_sizes": list(report.ablation_sizes) if report.ablation_sizes else None,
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
        "extra_metrics": report.extra_metrics,
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="netflix-intel",
        description="Run modular unsupervised clustering on Netflix catalogue datasets.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Execute a clustering pipeline from YAML config.")
    run_cmd.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    run_cmd.add_argument("--k", type=int, default=None, help="Override target cluster count k.")
    run_cmd.add_argument(
        "--ablate",
        type=str,
        default=None,
        help="Optional feature name to drop for ablation comparison.",
    )
    run_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write report.json and diagnostic plots.",
    )
    run_cmd.add_argument("--json-logs", action="store_true", help="Emit JSON-formatted logs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        configure_logging(json_format=args.json_logs)
        config = PipelineConfig.from_yaml(args.config)
        if args.k is not None:
            config = replace(config, clustering=replace(config.clustering, n_clusters=args.k))

        pipeline = ClusteringPipeline(config)
        report, _ = pipeline.run(
            ablation_drop_feature=args.ablate,
            plot_dir=args.output_dir,
        )
        payload = report_to_dict(report)

        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            report_path = args.output_dir / "report.json"
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        print(json.dumps(payload, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
