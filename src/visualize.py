"""Generate high-DPI decision boundary and log-scale runtime speedup charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

from src.benchmark import RESULTS_PATH, run_benchmarks
from src.knn import KNNClassifier
from src.preprocessing import StandardScaler

matplotlib.use("Agg")

ASSETS_DIR = Path("assets")


def plot_decision_boundaries(
    output_path: Path = ASSETS_DIR / "decision_boundaries.png",
) -> None:
    """Plot 1x3 bias-variance decision boundaries on `make_moons` for k=1, k=7, k=35."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    X, y = make_moons(n_samples=320, noise=0.26, random_state=42)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    x_min, x_max = X_train[:, 0].min() - 0.6, X_train[:, 0].max() + 0.6
    y_min, y_max = X_train[:, 1].min() - 0.6, X_train[:, 1].max() + 0.6
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 260),
        np.linspace(y_min, y_max, 260),
    )
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    bg_cmap = ListedColormap(["#dbeafe", "#fee2e2"])
    pt_cmap = ListedColormap(["#1d4ed8", "#dc2626"])

    configs = [
        (1, "k = 1 (Overfitting / High Variance)"),
        (7, "k = 7 (Optimal Bias-Variance Tradeoff)"),
        (35, "k = 35 (Underfitting / High Bias)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharex=True, sharey=True)

    for ax, (k, title) in zip(axes, configs, strict=True):
        clf = KNNClassifier(n_neighbors=k, metric="euclidean", weights="uniform").fit(
            X_train, y_train
        )
        Z = clf.predict(grid_points).reshape(xx.shape)
        train_acc = clf.score(X_train, y_train) * 100.0
        test_acc = clf.score(X_test, y_test) * 100.0

        ax.contourf(xx, yy, Z, cmap=bg_cmap, alpha=0.85)
        ax.contour(xx, yy, Z, levels=[0.5], colors="#334155", linewidths=1.2, alpha=0.75)
        ax.scatter(
            X_train[:, 0],
            X_train[:, 1],
            c=y_train,
            cmap=pt_cmap,
            s=26,
            edgecolors="white",
            linewidths=0.5,
            alpha=0.85,
            label="Train",
        )
        ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=y_test,
            cmap=pt_cmap,
            marker="^",
            s=36,
            edgecolors="#111827",
            linewidths=0.6,
            alpha=0.95,
            label="Test",
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Standardized Feature 1", fontsize=10)
        ax.text(
            0.03,
            0.04,
            f"Train Acc: {train_acc:.1f}%\nTest Acc:  {test_acc:.1f}%",
            transform=ax.transAxes,
            fontsize=9.2,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#94a3b8"},
        )

    axes[0].set_ylabel("Standardized Feature 2", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8.8, frameon=True)
    fig.suptitle(
        "Pure-NumPy KNN Decision Boundaries on make_moons (Effect of k)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_speedup_benchmark(
    results_path: Path = RESULTS_PATH,
    output_path: Path = ASSETS_DIR / "speedup_benchmark.png",
) -> None:
    """Plot log-scale runtime comparison (Naive Loops vs. Vectorized NumPy vs. Scikit-Learn)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if results_path.exists():
        payload: dict[str, Any] = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        payload = run_benchmarks(output_path=results_path, update_readme=False)

    rows = payload["benchmarks"]
    labels = [f"N = {r['n_train']:,}" for r in rows]
    naive_ms = [r["naive_loop_ms"] for r in rows]
    vec_ms = [r["vectorized_numpy_ms"] for r in rows]
    sk_ms = [r["sklearn_brute_ms"] for r in rows]
    speedups = [r["speedup_vs_naive"] for r in rows]

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.grid(axis="y", linestyle="--", alpha=0.45, which="both")
    ax.set_axisbelow(True)

    b1 = ax.bar(x - width, naive_ms, width, label="Naive Python Loops", color="#ef4444")
    b2 = ax.bar(x, vec_ms, width, label="Vectorized NumPy (Ours)", color="#2563eb")
    b3 = ax.bar(x + width, sk_ms, width, label="Scikit-Learn (Brute-Force)", color="#10b981")

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylabel("Query Runtime for 200 Test Points (ms, Log Scale)", fontsize=11)
    ax.set_title(
        "KNN Inference Runtime: Naive Loops vs. Vectorized NumPy vs. Scikit-Learn",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            txt = f"{val:,.0f}" if val >= 100 else f"{val:.2f}"
            ax.annotate(
                f"{txt} ms",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1f2937",
            )

    # Speedup badges above each group
    for idx, sp in enumerate(speedups):
        top_y = max(naive_ms[idx], vec_ms[idx], sk_ms[idx]) * 2.15
        ax.text(
            x[idx],
            top_y,
            f"Vectorized: {sp:,.0f}x faster than Naive",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#1e40af",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
        )

    ax.set_ylim(min(vec_ms + sk_ms) * 0.4, max(naive_ms) * 4.5)
    ax.legend(loc="upper left", frameon=True, fontsize=9.8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """CLI entrypoint for `python -m src.visualize`."""
    plot_decision_boundaries()
    plot_speedup_benchmark()
    print(f"Saved decision boundary plot -> {ASSETS_DIR / 'decision_boundaries.png'}")
    print(f"Saved speedup benchmark plot -> {ASSETS_DIR / 'speedup_benchmark.png'}")


if __name__ == "__main__":
    main()
