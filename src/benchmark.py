"""Benchmark Naive Python Loop KNN vs. Vectorized NumPy KNN vs. Scikit-Learn Brute-Force."""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN

from src.knn import KNNClassifier
from src.preprocessing import StandardScaler

RESULTS_PATH = Path("results/benchmark_results.json")
README_PATH = Path("README.md")
TABLE_START = "<!-- BENCHMARK_TABLE_START -->"
TABLE_END = "<!-- BENCHMARK_TABLE_END -->"


class NaiveLoopKNNClassifier:
    """Reference naive nested-for-loop KNN implementation to demonstrate vectorization gains."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors
        self._X_train: list[list[float]] = []
        self._y_train: list[int] = []

    def fit(self, X: NDArray[np.float64], y: NDArray[np.intp]) -> NaiveLoopKNNClassifier:
        self._X_train = X.tolist()
        self._y_train = [int(v) for v in y.tolist()]
        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.intp]:
        X_test = X.tolist()
        preds: list[int] = []
        n_features = len(self._X_train[0])

        for x_q in X_test:
            distances: list[tuple[float, int]] = []
            for idx, x_tr in enumerate(self._X_train):
                sq_sum = 0.0
                for j in range(n_features):
                    diff = x_q[j] - x_tr[j]
                    sq_sum += diff * diff
                distances.append((math.sqrt(sq_sum), self._y_train[idx]))

            distances.sort(key=lambda pair: pair[0])
            top_labels = [label for _, label in distances[: self.n_neighbors]]
            counts = Counter(top_labels)
            # Break ties deterministically by smallest class label (matching sklearn)
            winner = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            preds.append(winner)

        return np.asarray(preds, dtype=np.intp)


def _time_callable_ms(fn: Any, repeats: int = 1) -> tuple[Any, float]:
    """Measure mean execution time in milliseconds across `repeats` runs."""
    result = None
    start = time.perf_counter()
    for _ in range(repeats):
        result = fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / repeats
    return result, round(elapsed_ms, 2)


def run_benchmarks(
    dataset_sizes: tuple[int, ...] = (500, 2000, 5000),
    n_test: int = 200,
    n_features: int = 20,
    n_neighbors: int = 5,
    random_state: int = 42,
    output_path: Path = RESULTS_PATH,
    update_readme: bool = True,
    readme_path: Path = README_PATH,
) -> dict[str, Any]:
    """Run timing and exact-parity benchmarks across dataset sizes."""
    rows: list[dict[str, Any]] = []

    for n_train in dataset_sizes:
        X_all, y_all = make_classification(
            n_samples=n_train + n_test,
            n_features=n_features,
            n_informative=12,
            n_redundant=4,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=random_state + n_train,
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_all[:n_train])
        X_test = scaler.transform(X_all[n_train:])
        y_train = y_all[:n_train]
        y_test = y_all[n_train:]

        # 1. Naive nested Python loops
        naive = NaiveLoopKNNClassifier(n_neighbors=n_neighbors).fit(X_train, y_train)
        naive_preds, naive_ms = _time_callable_ms(lambda m=naive, x=X_test: m.predict(x), repeats=1)

        # 2. Vectorized pure NumPy KNN (average 5 runs after 1 warm-up for stable BLAS timing)
        vec = KNNClassifier(
            n_neighbors=n_neighbors,
            metric="euclidean",
            weights="uniform",
            batch_size=1024,
        ).fit(X_train, y_train)
        _ = vec.predict(X_test)
        vec_preds, vec_ms = _time_callable_ms(lambda m=vec, x=X_test: m.predict(x), repeats=5)

        # 3. Scikit-Learn brute-force KNN
        sk = SklearnKNN(
            n_neighbors=n_neighbors,
            metric="euclidean",
            weights="uniform",
            algorithm="brute",
        ).fit(X_train, y_train)
        _ = sk.predict(X_test)
        sk_preds, sk_ms = _time_callable_ms(lambda m=sk, x=X_test: m.predict(x), repeats=5)

        exact_parity_sklearn = float(np.mean(vec_preds == sk_preds) * 100.0)
        exact_parity_naive = float(np.mean(vec_preds == naive_preds) * 100.0)
        acc_vec = float(np.mean(vec_preds == y_test) * 100.0)
        acc_sk = float(np.mean(sk_preds == y_test) * 100.0)
        speedup_vs_naive = round(naive_ms / max(vec_ms, 0.01), 1)

        rows.append(
            {
                "n_train": n_train,
                "n_test": n_test,
                "n_features": n_features,
                "n_neighbors": n_neighbors,
                "naive_loop_ms": naive_ms,
                "vectorized_numpy_ms": vec_ms,
                "sklearn_brute_ms": sk_ms,
                "speedup_vs_naive": speedup_vs_naive,
                "exact_match_vs_sklearn_pct": round(exact_parity_sklearn, 2),
                "exact_match_vs_naive_pct": round(exact_parity_naive, 2),
                "accuracy_vectorized_pct": round(acc_vec, 2),
                "accuracy_sklearn_pct": round(acc_sk, 2),
            }
        )

    payload: dict[str, Any] = {
        "config": {
            "dataset_sizes": list(dataset_sizes),
            "n_test": n_test,
            "n_features": n_features,
            "n_neighbors": n_neighbors,
            "metric": "euclidean",
        },
        "benchmarks": rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if update_readme:
        inject_benchmark_table(payload, readme_path=readme_path)

    return payload


def format_benchmark_markdown(payload: dict[str, Any]) -> str:
    """Format benchmark results into a clean recruiter-ready Markdown table."""
    lines = [
        (
            "| Train Size (`N`) | Naive Python Loops | Vectorized NumPy | "
            "Scikit-Learn (Brute) | Speedup vs. Naive | Exact Parity vs. Sklearn |"
        ),
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in payload["benchmarks"]:
        lines.append(
            f"| **{r['n_train']:,}** | {r['naive_loop_ms']:,.2f} ms | "
            f"**{r['vectorized_numpy_ms']:,.2f} ms** | {r['sklearn_brute_ms']:,.2f} ms | "
            f"**{r['speedup_vs_naive']:,.1f}x** | {r['exact_match_vs_sklearn_pct']:.1f}% "
            f"(Acc: {r['accuracy_vectorized_pct']:.1f}%) |"
        )
    return "\n".join(lines)


def inject_benchmark_table(payload: dict[str, Any], readme_path: Path = README_PATH) -> bool:
    """Replace benchmark table between marker comments in README.md."""
    if not readme_path.exists():
        return False
    content = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"{re.escape(TABLE_START)}.*?{re.escape(TABLE_END)}",
        flags=re.DOTALL,
    )
    if not pattern.search(content):
        return False
    table = format_benchmark_markdown(payload)
    updated = pattern.sub(f"{TABLE_START}\n{table}\n{TABLE_END}", content, count=1)
    readme_path.write_text(updated, encoding="utf-8")
    return True


def main() -> None:
    """CLI entrypoint for `python -m src.benchmark`."""
    parser = argparse.ArgumentParser(description="Benchmark vectorized NumPy KNN implementations.")
    parser.add_argument(
        "--no-update-readme",
        action="store_true",
        help="Do not inject the benchmark table into README.md.",
    )
    args = parser.parse_args()

    payload = run_benchmarks(update_readme=not args.no_update_readme)
    print("\n=== Vectorized NumPy KNN Runtime & Parity Benchmark ===\n")
    print(format_benchmark_markdown(payload))
    print(f"\nSaved JSON benchmark results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
