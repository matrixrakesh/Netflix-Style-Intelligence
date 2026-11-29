"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_CSV = PROJECT_ROOT / "data" / "netflix_titles.csv"


@pytest.fixture(scope="session")
def canonical_csv_path() -> Path:
    """Return path to the canonical netflix_titles.csv dataset."""
    assert CANONICAL_CSV.exists(), f"Missing canonical CSV at {CANONICAL_CSV}"
    return CANONICAL_CSV


@pytest.fixture()
def sample_catalogue_df() -> pd.DataFrame:
    """Small synthetic catalogue covering Movie, TV Show, missing ratings, and trailing commas."""
    return pd.DataFrame([
        {
            "show_id": "s1",
            "type": "TV Show",
            "title": "Show Alpha",
            "director": "",
            "cast": "Actor A",
            "country": "United States, Canada",
            "date_added": "January 1, 2020",
            "release_year": 2020,
            "rating": "TV-MA",
            "duration": "3 Seasons",
            "listed_in": "TV Dramas, Crime TV Shows",
            "description": "Desc 1",
        },
        {
            "show_id": "s2",
            "type": "TV Show",
            "title": "Kids Show Beta",
            "director": "",
            "cast": "Actor B",
            "country": None,
            "date_added": "February 1, 2019",
            "release_year": 2018,
            "rating": "TV-Y7",
            "duration": "1 Season",
            "listed_in": "Kids' TV",
            "description": "Desc 2",
        },
        {
            "show_id": "s3",
            "type": "TV Show",
            "title": "Unrated Show",
            "director": "",
            "cast": "",
            "country": "Japan",
            "date_added": "March 1, 2020",
            "release_year": 2019,
            "rating": None,
            "duration": "2 Seasons",
            "listed_in": "Anime Series",
            "description": "Desc 3",
        },
        {
            "show_id": "s4",
            "type": "Movie",
            "title": "Short Film Too Short",
            "director": "Dir 1",
            "cast": "Actor C",
            "country": "United States,",
            "date_added": "April 1, 2020",
            "release_year": 2015,
            "rating": "PG",
            "duration": "25 min",
            "listed_in": "Comedies",
            "description": "Desc 4",
        },
        {
            "show_id": "s5",
            "type": "Movie",
            "title": "Feature Movie Valid",
            "director": "Dir 2",
            "cast": "Actor D",
            "country": "France, Belgium,",
            "date_added": "May 1, 2020",
            "release_year": 2016,
            "rating": "PG-13",
            "duration": "105 min",
            "listed_in": "Dramas, International Movies",
            "description": "Desc 5",
        },
        {
            "show_id": "s6",
            "type": "Movie",
            "title": "Feature Movie Kids",
            "director": "Dir 3",
            "cast": "Actor E",
            "country": "United Kingdom",
            "date_added": "June 1, 2020",
            "release_year": 2019,
            "rating": "G",
            "duration": "85 min",
            "listed_in": "Children & Family Movies",
            "description": "Desc 6",
        },
    ])
