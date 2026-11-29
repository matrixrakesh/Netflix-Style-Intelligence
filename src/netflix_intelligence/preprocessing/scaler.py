"""Feature scaling wrapper enforcing alignment and validation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import StandardScaler

from netflix_intelligence.exceptions import ModelNotFittedError, PreprocessingError


class FeatureScaler:
    """Encapsulates StandardScaler with shape, finiteness, and fit-state guards."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._feature_names: tuple[str, ...] = ()
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Return True after fit or fit_transform succeeds."""
        return self._is_fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Feature names associated with fitted columns."""
        if not self._is_fitted:
            raise ModelNotFittedError("FeatureScaler has not been fitted yet")
        return self._feature_names

    @property
    def means_(self) -> NDArray[np.float64]:
        """Fitted empirical feature means."""
        if not self._is_fitted:
            raise ModelNotFittedError("FeatureScaler has not been fitted yet")
        return np.asarray(self._scaler.mean_, dtype=np.float64)

    @property
    def stds_(self) -> NDArray[np.float64]:
        """Fitted empirical feature standard deviations."""
        if not self._is_fitted:
            raise ModelNotFittedError("FeatureScaler has not been fitted yet")
        return np.asarray(self._scaler.scale_, dtype=np.float64)

    def fit_transform(
        self,
        matrix: NDArray[np.float64],
        *,
        feature_names: tuple[str, ...],
    ) -> NDArray[np.float64]:
        """Validate numeric matrix, fit StandardScaler, and return scaled array."""
        self._validate_matrix(matrix, expected_cols=len(feature_names))
        scaled = np.asarray(self._scaler.fit_transform(matrix), dtype=np.float64)
        self._feature_names = feature_names
        self._is_fitted = True
        return scaled

    def transform(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        """Transform new feature rows using fitted mean and scale."""
        if not self._is_fitted:
            raise ModelNotFittedError("Cannot call transform() before fit_transform()")
        self._validate_matrix(matrix, expected_cols=len(self._feature_names))
        return np.asarray(self._scaler.transform(matrix), dtype=np.float64)

    @staticmethod
    def _validate_matrix(matrix: NDArray[np.float64], *, expected_cols: int) -> None:
        if matrix.ndim != 2:
            raise PreprocessingError(
                "Feature matrix must be 2-dimensional",
                context={"ndim": matrix.ndim},
            )
        if matrix.shape[0] == 0:
            raise PreprocessingError("Feature matrix cannot have zero rows")
        if matrix.shape[1] != expected_cols:
            raise PreprocessingError(
                "Feature matrix column count does not match feature_names",
                context={"actual_cols": matrix.shape[1], "expected_cols": expected_cols},
            )
        if not np.isfinite(matrix).all():
            raise PreprocessingError("Feature matrix contains NaN or infinite values")
