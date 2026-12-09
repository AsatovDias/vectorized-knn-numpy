"""Pure-NumPy feature standardization with zero-variance protection."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance (pure NumPy).

    Follows the scikit-learn transformer API (`fit`, `transform`, `fit_transform`,
    `inverse_transform`). Features with zero variance are assigned a scale of `1.0`
    so constant columns transform cleanly to `0.0` without `NaN` or division-by-zero errors.
    """

    def __init__(self) -> None:
        self.mean_: NDArray[np.float64] | None = None
        self.scale_: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _validate_2d(X: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}.")
        if arr.shape[0] == 0:
            raise ValueError("Input array must contain at least one sample.")
        return arr

    def fit(self, X: ArrayLike) -> StandardScaler:
        """Compute per-feature mean and standard deviation from training data."""
        arr = self._validate_2d(X)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        # Guard against zero-variance (constant) columns
        self.scale_ = np.where(std == 0.0, 1.0, std)
        self.n_features_in_ = int(arr.shape[1])
        return self

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Standardize features using the fitted mean and standard deviation."""
        if self.mean_ is None or self.scale_ is None or self.n_features_in_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform().")
        arr = self._validate_2d(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {arr.shape[1]}.")
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to data, then transform it."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Scale standardized features back to the original feature space."""
        if self.mean_ is None or self.scale_ is None or self.n_features_in_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling inverse_transform().")
        arr = self._validate_2d(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {arr.shape[1]}.")
        return arr * self.scale_ + self.mean_
