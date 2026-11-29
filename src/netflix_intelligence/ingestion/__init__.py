"""Data ingestion interfaces and loaders."""

from netflix_intelligence.ingestion.base import DataLoader
from netflix_intelligence.ingestion.csv_loader import REQUIRED_COLUMNS, CsvCatalogueLoader

__all__ = ["CsvCatalogueLoader", "DataLoader", "REQUIRED_COLUMNS"]
