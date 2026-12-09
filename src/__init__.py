"""Pure-NumPy vectorized K-Nearest Neighbors and feature preprocessing."""

from src.knn import KNNClassifier, KNNRegressor
from src.preprocessing import StandardScaler

__all__ = ["KNNClassifier", "KNNRegressor", "StandardScaler"]
__version__ = "0.1.0"
