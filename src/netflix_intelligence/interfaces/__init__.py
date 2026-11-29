"""CLI and FastAPI interface exports."""

from netflix_intelligence.interfaces.api import CatalogueInferenceService, create_app
from netflix_intelligence.interfaces.cli import main, report_to_dict

__all__ = ["CatalogueInferenceService", "create_app", "main", "report_to_dict"]
