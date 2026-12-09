"""Comprehensive tests for pure-NumPy KNNClassifier, KNNRegressor, and StandardScaler."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.neighbors import (
    KNeighborsClassifier as SklearnKNNClassifier,
)
from sklearn.neighbors import (
    KNeighborsRegressor as SklearnKNNRegressor,
)
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from src.knn import DistanceMetric, KNNClassifier, KNNRegressor, WeightScheme
from src.preprocessing import StandardScaler


@pytest.fixture(scope="module")
def classification_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = make_classification(
        n_samples=260,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:200])
    X_test = scaler.transform(X[200:])
    return X_train, y[:200], X_test, y[200:]


@pytest.fixture(scope="module")
def regression_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = make_regression(
        n_samples=240,
        n_features=10,
        n_informative=7,
        noise=4.0,
        random_state=42,
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:180])
    X_test = scaler.transform(X[180:])
    return X_train, y[:180], X_test, y[180:]


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_classifier_exact_parity_with_sklearn(
    classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    metric: DistanceMetric,
    weights: WeightScheme,
) -> None:
    X_train, y_train, X_test, _ = classification_data

    ours = KNNClassifier(n_neighbors=7, metric=metric, weights=weights, batch_size=32).fit(
        X_train, y_train
    )
    sk = SklearnKNNClassifier(n_neighbors=7, metric=metric, weights=weights, algorithm="brute").fit(
        X_train, y_train
    )

    np.testing.assert_array_equal(ours.predict(X_test), sk.predict(X_test))
    np.testing.assert_allclose(ours.predict_proba(X_test), sk.predict_proba(X_test), atol=1e-7)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_regressor_exact_parity_with_sklearn(
    regression_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    metric: DistanceMetric,
    weights: WeightScheme,
) -> None:
    X_train, y_train, X_test, _ = regression_data

    ours = KNNRegressor(n_neighbors=7, metric=metric, weights=weights, batch_size=32).fit(
        X_train, y_train
    )
    sk = SklearnKNNRegressor(n_neighbors=7, metric=metric, weights=weights, algorithm="brute").fit(
        X_train, y_train
    )

    np.testing.assert_allclose(ours.predict(X_test), sk.predict(X_test), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_batched_vs_unbatched_equivalence(
    classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regression_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    metric: DistanceMetric,
) -> None:
    X_tr_c, y_tr_c, X_te_c, _ = classification_data
    clf_batched = KNNClassifier(
        n_neighbors=5, metric=metric, weights="distance", batch_size=13
    ).fit(X_tr_c, y_tr_c)
    clf_full = KNNClassifier(n_neighbors=5, metric=metric, weights="distance", batch_size=None).fit(
        X_tr_c, y_tr_c
    )
    np.testing.assert_array_equal(clf_batched.predict(X_te_c), clf_full.predict(X_te_c))
    np.testing.assert_allclose(clf_batched.predict_proba(X_te_c), clf_full.predict_proba(X_te_c))

    X_tr_r, y_tr_r, X_te_r, _ = regression_data
    reg_batched = KNNRegressor(n_neighbors=5, metric=metric, weights="distance", batch_size=11).fit(
        X_tr_r, y_tr_r
    )
    reg_full = KNNRegressor(n_neighbors=5, metric=metric, weights="distance", batch_size=None).fit(
        X_tr_r, y_tr_r
    )
    np.testing.assert_allclose(reg_batched.predict(X_te_r), reg_full.predict(X_te_r))


def test_edge_cases_k1_k_n_train_and_identical_zero_distance_points(
    classification_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    regression_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    X_train, y_train, X_test, _ = classification_data
    n_train = len(X_train)

    # Edge case 1: k = 1
    clf_k1 = KNNClassifier(n_neighbors=1).fit(X_train, y_train)
    sk_k1 = SklearnKNNClassifier(n_neighbors=1, algorithm="brute").fit(X_train, y_train)
    np.testing.assert_array_equal(clf_k1.predict(X_test), sk_k1.predict(X_test))

    # Edge case 2: k = n_train (global majority / global mean)
    clf_all = KNNClassifier(n_neighbors=n_train, weights="uniform").fit(X_train, y_train)
    sk_all = SklearnKNNClassifier(n_neighbors=n_train, weights="uniform", algorithm="brute").fit(
        X_train, y_train
    )
    np.testing.assert_array_equal(clf_all.predict(X_test), sk_all.predict(X_test))

    # Edge case 3: Exact identical query points (distance == 0) under distance weighting
    clf_dist = KNNClassifier(n_neighbors=5, weights="distance").fit(X_train, y_train)
    sk_dist = SklearnKNNClassifier(n_neighbors=5, weights="distance", algorithm="brute").fit(
        X_train, y_train
    )
    exact_queries = X_train[:10]
    np.testing.assert_array_equal(clf_dist.predict(exact_queries), y_train[:10])
    np.testing.assert_allclose(
        clf_dist.predict_proba(exact_queries), sk_dist.predict_proba(exact_queries), atol=1e-7
    )

    X_tr_r, y_tr_r, _, _ = regression_data
    reg_dist = KNNRegressor(n_neighbors=5, weights="distance").fit(X_tr_r, y_tr_r)
    np.testing.assert_allclose(reg_dist.predict(X_tr_r[:10]), y_tr_r[:10], atol=1e-7)


def test_standard_scaler_parity_zero_variance_and_knn_scaling_impact() -> None:
    rng = np.random.default_rng(42)
    X_raw = np.column_stack(
        [
            rng.normal(0.0, 1.0, size=120),
            rng.normal(5000.0, 2000.0, size=120),  # Huge uninformative scale
            np.full(120, 7.0),  # Constant zero-variance column
        ]
    )
    # True label depends purely on feature 0 (unit scale)
    y = (X_raw[:, 0] > 0.0).astype(int)

    ours_scaler = StandardScaler()
    sk_scaler = SklearnStandardScaler()
    X_ours = ours_scaler.fit_transform(X_raw)
    X_sk = sk_scaler.fit_transform(X_raw)

    np.testing.assert_allclose(X_ours, X_sk, atol=1e-12)
    assert not np.isnan(X_ours).any()
    np.testing.assert_allclose(X_ours[:, 2], 0.0)
    np.testing.assert_allclose(ours_scaler.inverse_transform(X_ours), X_raw, atol=1e-10)

    # Scaling drastically improves Euclidean KNN accuracy when feature scales differ by >1000x
    unscaled_acc = KNNClassifier(n_neighbors=5).fit(X_raw[:80], y[:80]).score(X_raw[80:], y[80:])
    scaled_acc = KNNClassifier(n_neighbors=5).fit(X_ours[:80], y[:80]).score(X_ours[80:], y[80:])
    assert scaled_acc > unscaled_acc + 0.25


def test_validation_guards() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0, 1])

    with pytest.raises(ValueError, match="n_neighbors"):
        KNNClassifier(n_neighbors=0)
    with pytest.raises(ValueError, match="Unsupported metric"):
        KNNClassifier(metric="chebyshev")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot exceed"):
        KNNClassifier(n_neighbors=5).fit(X, y)
    with pytest.raises(RuntimeError, match="must be fitted"):
        KNNClassifier(n_neighbors=1).predict(X)
