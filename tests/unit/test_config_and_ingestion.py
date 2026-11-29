"""Unit tests for configuration, logging, and CSV ingestion."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from netflix_intelligence.config.logging_config import (
    StructuredFormatter,
    configure_logging,
    get_logger,
)
from netflix_intelligence.config.settings import (
    ClusteringConfig,
    PipelineConfig,
    PreprocessingConfig,
)
from netflix_intelligence.domain.enums import MediaType
from netflix_intelligence.exceptions import (
    ConfigurationError,
    DataLoadError,
    SchemaValidationError,
)
from netflix_intelligence.ingestion.csv_loader import CsvCatalogueLoader


def test_load_tv_yaml_config(tmp_path: Path) -> None:
    cfg = PipelineConfig.from_yaml(Path("configs/tv_shows_default.yaml"))
    assert cfg.media_type is MediaType.TV_SHOW
    assert cfg.random_state == 42
    assert cfg.features == ("seasons", "release_year", "maturity", "n_genres", "n_countries")
    assert cfg.clustering.n_clusters == 4


def test_invalid_configs_raise_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        PipelineConfig.from_yaml(tmp_path / "does_not_exist.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("media_type: invalid_type\nfeatures: [a]\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        PipelineConfig.from_yaml(bad_yaml)

    with pytest.raises(ConfigurationError):
        PreprocessingConfig(min_duration=200.0, max_duration=100.0)

    with pytest.raises(ConfigurationError):
        ClusteringConfig(n_clusters=1)


def test_csv_loader_success_and_error_paths(tmp_path: Path, canonical_csv_path: Path) -> None:
    loader = CsvCatalogueLoader(canonical_csv_path)
    df = loader.load()
    assert len(df) == 7787

    with pytest.raises(DataLoadError):
        CsvCatalogueLoader(tmp_path / "missing.csv").load()

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError):
        CsvCatalogueLoader(empty_file).load()

    headers_only = tmp_path / "headers_only.csv"
    headers_only.write_text(
        "type,title,release_year,rating,duration,listed_in,country\n",
        encoding="utf-8",
    )
    with pytest.raises(SchemaValidationError):
        CsvCatalogueLoader(headers_only).load()

    missing_cols = tmp_path / "missing_cols.csv"
    missing_cols.write_text("type,title\nMovie,Test\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError):
        CsvCatalogueLoader(missing_cols).load()


def test_structured_logging_json_and_text() -> None:
    configure_logging(logging.INFO, json_format=True)
    logger = get_logger("test")
    record = logger.makeRecord(
        name=logger.name,
        level=logging.INFO,
        fn="test.py",
        lno=1,
        msg="hello",
        args=(),
        exc_info=None,
        extra={"rows": 10},
    )
    json_out = StructuredFormatter(json_format=True).format(record)
    parsed = json.loads(json_out)
    assert parsed["message"] == "hello"
    assert parsed["context"]["rows"] == 10

    text_out = StructuredFormatter(json_format=False).format(record)
    assert "rows=10" in text_out
