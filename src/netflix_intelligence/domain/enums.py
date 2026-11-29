"""Domain enumerations for media types, maturity tiers, and clustering options."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class MediaType(StrEnum):
    """Supported Netflix catalogue media categories."""

    MOVIE = "movie"
    TV_SHOW = "tv_show"

    @property
    def csv_label(self) -> str:
        """Return the exact string value used in netflix_titles.csv."""
        return "Movie" if self is MediaType.MOVIE else "TV Show"


class MaturityLevel(IntEnum):
    """Ordinal age-rating tiers used across movies and TV shows."""

    KIDS = 0
    PARENTAL_GUIDANCE = 1
    TEENS = 2
    ADULTS = 3


class LinkageMethod(StrEnum):
    """Supported agglomerative hierarchical linkage criteria."""

    WARD = "ward"
    COMPLETE = "complete"
    AVERAGE = "average"
    SINGLE = "single"
