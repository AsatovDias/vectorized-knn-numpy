"""Zero-loop vectorized K-Nearest Neighbors (Classifier & Regressor) in pure NumPy.

Key algorithmic optimizations:
    1. Euclidean distance via matrix expansion:
       ||a - b||_2^2 = ||a||_2^2 + ||b||_2^2 - 2 (a @ b.T)
       with np.maximum(..., 0.0) numerical stability guard and precomputed ||X_train||_2^2.
    2. Manhattan distance via 3D NumPy broadcasting:
       sum(|X[:, None, :] - X_train[None, :, :]|, axis=2).
    3. Cosine distance via pre-normalized matrix multiplication:
       1 - (X_norm @ X_train_norm.T).
    4. O(N) top-k neighbor selection via np.argpartition instead of O(N log N) full sorting.
    5. Memory-safe mini-batching over query samples to prevent OOM on large distance matrices.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

DistanceMetric = Literal["euclidean", "manhattan", "cosine"]
WeightScheme = Literal["uniform", "distance"]

_VALID_METRICS: frozenset[str] = frozenset({"euclidean", "manhattan", "cosine"})
_VALID_WEIGHTS: frozenset[str] = frozenset({"uniform", "distance"})


class _BaseKNN:
    """Shared vectorized distance, batching, and top-k neighbor selection base class."""

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: DistanceMetric = "euclidean",
        weights: WeightScheme = "uniform",
        batch_size: int | None = 1024,
        eps: float = 1e-12,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError(f"n_neighbors must be >= 1, got {n_neighbors}.")
        if metric not in _VALID_METRICS:
            raise ValueError(
                f"Unsupported metric '{metric}'. Choose from {sorted(_VALID_METRICS)}."
            )
        if weights not in _VALID_WEIGHTS:
            raise ValueError(
                f"Unsupported weights '{weights}'. Choose from {sorted(_VALID_WEIGHTS)}."
            )
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be None or >= 1, got {batch_size}.")

        self.n_neighbors = n_neighbors
        self.metric: DistanceMetric = metric
        self.weights: WeightScheme = weights
        self.batch_size = batch_size
        self.eps = eps

        self._X_train: NDArray[np.float64] | None = None
        self._X_train_sq_norms: NDArray[np.float64] | None = None
        self._X_train_norm: NDArray[np.float64] | None = None
        self.n_features_in_: int | None = None

    @staticmethod
    def _validate_X(X: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix, got shape {arr.shape}.")
        if arr.shape[0] == 0:
            raise ValueError("Input feature matrix must contain at least one sample.")
        return arr

    def _fit_features(self, X: ArrayLike) -> NDArray[np.float64]:
        X_arr = self._validate_X(X)
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) cannot exceed number of training "
                f"samples ({X_arr.shape[0]})."
            )

        self._X_train = X_arr
        self.n_features_in_ = int(X_arr.shape[1])

        # Precompute reusable norms once during fit() to speed up predict()
        self._X_train_sq_norms = np.sum(X_arr * X_arr, axis=1)
        norms = np.linalg.norm(X_arr, axis=1, keepdims=True)
        self._X_train_norm = X_arr / np.where(norms == 0.0, 1.0, norms)
        return X_arr

    def _check_is_fitted(self, X: ArrayLike) -> NDArray[np.float64]:
        if self._X_train is None or self.n_features_in_ is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before prediction.")
        X_arr = self._validate_X(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X_arr.shape[1]}.")
        return X_arr

    def _compute_distances(
        self,
        X_batch: NDArray[np.float64],
        squared: bool = False,
    ) -> NDArray[np.float64]:
        """Compute full pairwise distance matrix of shape `(n_batch, n_train)` without loops."""
        assert self._X_train is not None
        assert self._X_train_sq_norms is not None
        assert self._X_train_norm is not None

        if self.metric == "euclidean":
            # ||a - b||_2^2 = ||a||_2^2 + ||b||_2^2 - 2 (a @ b.T)
            x_sq = np.sum(X_batch * X_batch, axis=1, keepdims=True)
            dist_sq = x_sq + self._X_train_sq_norms[None, :] - 2.0 * (X_batch @ self._X_train.T)
            dist_sq = np.maximum(dist_sq, 0.0)
            return dist_sq if squared else np.sqrt(dist_sq)

        if self.metric == "manhattan":
            # 3D broadcasting: (n_batch, 1, d) - (1, n_train, d) -> sum over d
            return np.sum(
                np.abs(X_batch[:, None, :] - self._X_train[None, :, :]),
                axis=2,
            )

        if self.metric == "cosine":
            # Cosine distance = 1 - (a_hat @ b_hat.T)
            x_norms = np.linalg.norm(X_batch, axis=1, keepdims=True)
            x_normed = X_batch / np.where(x_norms == 0.0, 1.0, x_norms)
            similarity = x_normed @ self._X_train_norm.T
            return np.clip(1.0 - similarity, 0.0, 2.0)

        raise ValueError(f"Unsupported metric: {self.metric}")

    def _compute_neighbor_weights(
        self,
        top_dists: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute uniform or inverse-distance weights with exact zero-distance handling."""
        if self.weights == "uniform":
            return np.ones_like(top_dists, dtype=np.float64)

        # Match scikit-learn exact-match semantics: if any neighbor has distance ~0,
        # only zero-distance neighbors receive weight 1.0; otherwise use 1 / (d + eps).
        zero_mask = top_dists <= self.eps
        has_zero = np.any(zero_mask, axis=1, keepdims=True)
        inv_dists = 1.0 / (top_dists + self.eps)
        return np.where(has_zero, zero_mask.astype(np.float64), inv_dists)

    def _query_batch(
        self,
        X_batch: NDArray[np.float64],
    ) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
        """Find top-k neighbor indices and weights for one query batch using O(N) argpartition."""
        assert self._X_train is not None
        use_sq = self.metric == "euclidean"
        dists = self._compute_distances(X_batch, squared=use_sq)
        n_train = self._X_train.shape[0]
        k = self.n_neighbors

        if k == n_train:
            top_idx = np.broadcast_to(
                np.arange(n_train, dtype=np.intp), (X_batch.shape[0], n_train)
            ).copy()
        else:
            # O(N) partial selection rather than O(N log N) full sort
            top_idx = np.argpartition(dists, kth=k - 1, axis=1)[:, :k]

        top_dists = np.take_along_axis(dists, top_idx, axis=1)
        if use_sq:
            # Monotonicity of sqrt lets us avoid sqrt on the full (batch, n_train) matrix
            top_dists = np.sqrt(top_dists)
        weights = self._compute_neighbor_weights(top_dists)
        return top_idx, weights

    def _iter_batches(self, X_arr: NDArray[np.float64]) -> Iterator[NDArray[np.float64]]:
        """Yield slices of query samples respecting `batch_size` to cap peak memory usage."""
        n_samples = X_arr.shape[0]
        if self.batch_size is None or self.batch_size >= n_samples:
            yield X_arr
            return
        for start in range(0, n_samples, self.batch_size):
            yield X_arr[start : start + self.batch_size]


class KNNClassifier(_BaseKNN):
    """Vectorized K-Nearest Neighbors classifier implemented in pure NumPy."""

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: DistanceMetric = "euclidean",
        weights: WeightScheme = "uniform",
        batch_size: int | None = 1024,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            metric=metric,
            weights=weights,
            batch_size=batch_size,
            eps=eps,
        )
        self.classes_: NDArray[np.generic] | None = None
        self._y_train_idx: NDArray[np.intp] | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNNClassifier:
        """Fit the classifier by storing training features and encoded class labels."""
        X_arr = self._fit_features(X)
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"Expected 1D target array of length {X_arr.shape[0]}, got shape {y_arr.shape}."
            )
        classes, inverse_idx = np.unique(y_arr, return_inverse=True)
        self.classes_ = classes
        self._y_train_idx = inverse_idx.astype(np.intp)
        return self

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return class probability estimates of shape `(n_samples, n_classes)`."""
        X_arr = self._check_is_fitted(X)
        assert self.classes_ is not None
        assert self._y_train_idx is not None

        n_classes = len(self.classes_)
        proba_chunks: list[NDArray[np.float64]] = []

        for X_batch in self._iter_batches(X_arr):
            top_idx, weights = self._query_batch(X_batch)
            neighbor_classes = self._y_train_idx[top_idx]  # (batch_n, k)

            batch_votes = np.zeros((X_batch.shape[0], n_classes), dtype=np.float64)
            for class_idx in range(n_classes):
                batch_votes[:, class_idx] = np.sum(
                    np.where(neighbor_classes == class_idx, weights, 0.0),
                    axis=1,
                )

            row_sums = np.sum(batch_votes, axis=1, keepdims=True)
            proba_chunks.append(batch_votes / np.where(row_sums == 0.0, 1.0, row_sums))

        return np.vstack(proba_chunks)

    def predict(self, X: ArrayLike) -> NDArray[np.generic]:
        """Predict class labels for samples in `X`."""
        proba = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return mean classification accuracy on `(X, y)`."""
        y_arr = np.asarray(y)
        return float(np.mean(self.predict(X) == y_arr))


class KNNRegressor(_BaseKNN):
    """Vectorized K-Nearest Neighbors regressor implemented in pure NumPy."""

    def __init__(
        self,
        n_neighbors: int = 5,
        metric: DistanceMetric = "euclidean",
        weights: WeightScheme = "uniform",
        batch_size: int | None = 1024,
        eps: float = 1e-12,
    ) -> None:
        super().__init__(
            n_neighbors=n_neighbors,
            metric=metric,
            weights=weights,
            batch_size=batch_size,
            eps=eps,
        )
        self._y_train: NDArray[np.float64] | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> KNNRegressor:
        """Fit the regressor by storing training features and continuous targets."""
        X_arr = self._fit_features(X)
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"Expected 1D target array of length {X_arr.shape[0]}, got shape {y_arr.shape}."
            )
        self._y_train = y_arr
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict continuous target values for samples in `X`."""
        X_arr = self._check_is_fitted(X)
        assert self._y_train is not None

        pred_chunks: list[NDArray[np.float64]] = []
        for X_batch in self._iter_batches(X_arr):
            top_idx, weights = self._query_batch(X_batch)
            neighbor_targets = self._y_train[top_idx]
            weight_sums = np.sum(weights, axis=1)
            preds = np.sum(neighbor_targets * weights, axis=1) / np.where(
                weight_sums == 0.0, 1.0, weight_sums
            )
            pred_chunks.append(preds)

        return np.concatenate(pred_chunks)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return coefficient of determination R^2 on `(X, y)`."""
        y_true = np.asarray(y, dtype=np.float64)
        y_pred = self.predict(X)
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
