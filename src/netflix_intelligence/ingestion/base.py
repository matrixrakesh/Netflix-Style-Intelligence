"""Abstract interface for catalogue data loaders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DataLoader(ABC):
    """Abstract base class defining the contract for loading raw catalogue data."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Load and validate raw catalogue records into a DataFrame.

        Returns:
            Validated raw catalogue DataFrame.

        Raises:
            DataLoadError: When the data source cannot be read.
            SchemaValidationError: When required columns or constraints fail.
        """
