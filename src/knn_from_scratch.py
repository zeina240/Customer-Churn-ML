"""
K-Nearest Neighbors (KNN) Classifier implemented from scratch using NumPy.

Features:
- Vectorized Euclidean (and optional Manhattan) distance computation.
- Supports uniform and inverse-distance weighting.
- Binary and multiclass classification with deterministic tie-breaking
  (smallest class label, matching scikit-learn).
- Includes predict(), predict_proba(), score(), and explain_prediction()
  for manual tracing during practical defense.
- Built-in verification against sklearn.neighbors.KNeighborsClassifier.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np


class KNNFromScratch:
    """K-Nearest Neighbors classifier implemented strictly with NumPy."""

    def __init__(
        self,
        n_neighbors: int = 5,
        weights: Literal["uniform", "distance"] = "uniform",
        metric: Literal["euclidean", "manhattan"] = "euclidean",
    ) -> None:
        if not isinstance(n_neighbors, int) or n_neighbors < 1:
            raise ValueError(f"n_neighbors must be a positive integer, got {n_neighbors}.")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights must be 'uniform' or 'distance', got '{weights}'.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError(f"metric must be 'euclidean' or 'manhattan', got '{metric}'.")

        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self._y_encoded: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNFromScratch":
        """Store training samples (lazy learner: no explicit parameter fitting)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()

        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X and y length mismatch: {X_arr.shape[0]} vs {y_arr.shape[0]}."
            )
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) cannot exceed number of training samples ({X_arr.shape[0]})."
            )

        self.X_train_ = X_arr.copy()
        self.y_train_ = y_arr.copy()
        self.classes_, self._y_encoded = np.unique(y_arr, return_inverse=True)
        return self

    def _compute_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute pairwise distances of shape (n_query, n_train)."""
        if self.X_train_ is None:
            raise RuntimeError("Model must be fitted before computing distances.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
        if X_arr.shape[1] != self.X_train_.shape[1]:
            raise ValueError(
                f"Expected {self.X_train_.shape[1]} features, got {X_arr.shape[1]}."
            )

        if self.metric == "euclidean":
            # Stable squared-distance formula avoiding catastrophic cancellation:
            # compute directly in chunks to keep memory usage bounded.
            n_query = X_arr.shape[0]
            n_train = self.X_train_.shape[0]
            dists = np.empty((n_query, n_train), dtype=np.float64)
            chunk_size = 256
            for start in range(0, n_query, chunk_size):
                end = min(start + chunk_size, n_query)
                diff = X_arr[start:end, np.newaxis, :] - self.X_train_[np.newaxis, :, :]
                dists[start:end] = np.sqrt(np.sum(diff * diff, axis=2))
            return dists

        # Manhattan distance
        n_query = X_arr.shape[0]
        n_train = self.X_train_.shape[0]
        dists = np.empty((n_query, n_train), dtype=np.float64)
        chunk_size = 256
        for start in range(0, n_query, chunk_size):
            end = min(start + chunk_size, n_query)
            diff = np.abs(X_arr[start:end, np.newaxis, :] - self.X_train_[np.newaxis, :, :])
            dists[start:end] = np.sum(diff, axis=2)
        return dists

    def kneighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances, indices) of the k nearest neighbors for each row in X."""
        dists = self._compute_distances(X)
        # Stable sort ensures deterministic ordering matching scikit-learn brute-force
        # on exact distance ties.
        nn_idx = np.argsort(dists, axis=1, kind="stable")[:, : self.n_neighbors]
        row_idx = np.arange(dists.shape[0])[:, np.newaxis]
        nn_dists = dists[row_idx, nn_idx]
        return nn_dists, nn_idx

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute neighbor vote fractions (uncalibrated scores) per class."""
        if self._y_encoded is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict_proba.")

        nn_dists, nn_idx = self.kneighbors(X)
        nn_labels = self._y_encoded[nn_idx]
        n_query = nn_idx.shape[0]
        n_classes = len(self.classes_)
        proba = np.zeros((n_query, n_classes), dtype=np.float64)

        if self.weights == "uniform":
            for c in range(n_classes):
                proba[:, c] = np.sum(nn_labels == c, axis=1) / self.n_neighbors
        else:
            for i in range(n_query):
                d = nn_dists[i]
                zero_mask = d == 0.0
                if np.any(zero_mask):
                    # Match scikit-learn: if any neighbor has distance 0, only zero-distance
                    # neighbors receive equal weight.
                    w = zero_mask.astype(np.float64)
                else:
                    w = 1.0 / d
                w_sum = w.sum()
                for c in range(n_classes):
                    proba[i, c] = np.sum(w[nn_labels[i] == c]) / w_sum

        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels; ties resolve to the smallest class label."""
        if self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        proba = self.predict_proba(X)
        best_class_idx = np.argmax(proba, axis=1)
        return self.classes_[best_class_idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return classification accuracy on (X, y)."""
        y_arr = np.asarray(y).ravel()
        return float(np.mean(self.predict(X) == y_arr))

    def explain_prediction(self, x: np.ndarray) -> dict:
        """Return full neighbor details for a single sample (for manual tracing)."""
        if self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Model must be fitted before calling explain_prediction.")
        x_2d = np.asarray(x, dtype=np.float64).reshape(1, -1)
        nn_dists, nn_idx = self.kneighbors(x_2d)
        proba = self.predict_proba(x_2d)[0]
        pred = self.classes_[int(np.argmax(proba))]
        return {
            "n_neighbors": self.n_neighbors,
            "weights": self.weights,
            "metric": self.metric,
            "neighbor_indices": nn_idx[0].tolist(),
            "neighbor_distances": [round(float(d), 6) for d in nn_dists[0]],
            "neighbor_labels": [int(v) for v in self.y_train_[nn_idx[0]]],
            "class_scores": {str(int(c)): round(float(p), 6) for c, p in zip(self.classes_, proba)},
            "predicted_class": int(pred),
        }


def verify_against_sklearn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    k_values: tuple[int, ...] = (1, 3, 5, 7, 11, 15),
    weights_options: tuple[Literal["uniform", "distance"], ...] = ("uniform", "distance"),
) -> dict:
    """
    Verify KNNFromScratch directly against sklearn.neighbors.KNeighborsClassifier
    on the exact same training and evaluation inputs.
    """
    from sklearn.neighbors import KNeighborsClassifier

    checks = []
    for weights in weights_options:
        for k in k_values:
            scratch = KNNFromScratch(n_neighbors=k, weights=weights, metric="euclidean")
            scratch.fit(X_train, y_train)
            pred_s = scratch.predict(X_test)
            prob_s = scratch.predict_proba(X_test)

            skl = KNeighborsClassifier(
                n_neighbors=k,
                weights=weights,
                metric="euclidean",
                algorithm="brute",
            )
            skl.fit(X_train, y_train)
            pred_k = skl.predict(X_test)
            prob_k = skl.predict_proba(X_test)

            # Check whether exact boundary ties exist (kth distance == (k+1)th distance)
            dists_s = scratch._compute_distances(X_test)
            sorted_d = np.sort(dists_s, axis=1)
            has_boundary_tie = np.isclose(sorted_d[:, k - 1], sorted_d[:, k], atol=1e-12)
            n_boundary_ties = int(np.sum(has_boundary_tie))

            pred_agree = float(np.mean(pred_s == pred_k))
            non_tie_mask = ~has_boundary_tie
            non_tie_pred_agree = (
                float(np.mean(pred_s[non_tie_mask] == pred_k[non_tie_mask]))
                if np.any(non_tie_mask)
                else 1.0
            )
            max_prob_diff = float(np.max(np.abs(prob_s - prob_k)))
            non_tie_max_prob_diff = (
                float(np.max(np.abs(prob_s[non_tie_mask] - prob_k[non_tie_mask])))
                if np.any(non_tie_mask)
                else 0.0
            )

            acc_s = float(np.mean(pred_s == y_test))
            acc_k = float(np.mean(pred_k == y_test))

            checks.append(
                {
                    "k": k,
                    "weights": weights,
                    "scratch_accuracy": round(acc_s, 6),
                    "sklearn_accuracy": round(acc_k, 6),
                    "prediction_agreement": round(pred_agree, 6),
                    "n_mismatched_predictions": int(np.sum(pred_s != pred_k)),
                    "n_boundary_distance_ties": n_boundary_ties,
                    "non_tie_prediction_agreement": round(non_tie_pred_agree, 6),
                    "max_proba_abs_diff": float(f"{max_prob_diff:.3e}"),
                    "non_tie_max_proba_abs_diff": float(f"{non_tie_max_prob_diff:.3e}"),
                    "passed_strict_non_tie": bool(
                        non_tie_pred_agree == 1.0 and non_tie_max_prob_diff < 1e-10
                    ),
                }
            )

    # Also verify exact numerical match on a synthetic tie-free dataset
    rng = np.random.default_rng(42)
    syn_X_tr = rng.normal(size=(120, 5))
    syn_y_tr = (syn_X_tr[:, 0] + 0.5 * syn_X_tr[:, 1] > 0).astype(int)
    syn_X_te = rng.normal(size=(40, 5))
    scratch_syn = KNNFromScratch(n_neighbors=5, weights="uniform").fit(syn_X_tr, syn_y_tr)
    skl_syn = KNeighborsClassifier(n_neighbors=5, weights="uniform", algorithm="brute").fit(
        syn_X_tr, syn_y_tr
    )
    syn_exact_match = bool(
        np.array_equal(scratch_syn.predict(syn_X_te), skl_syn.predict(syn_X_te))
        and np.allclose(scratch_syn.predict_proba(syn_X_te), skl_syn.predict_proba(syn_X_te), atol=1e-12)
    )

    # Verify a small hand-traceable example (4 training points, 1 query)
    tiny_X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
    tiny_y = np.array([0, 0, 1, 1])
    tiny_q = np.array([0.5, 0.5])
    tiny_knn = KNNFromScratch(n_neighbors=3, weights="uniform").fit(tiny_X, tiny_y)
    tiny_trace = tiny_knn.explain_prediction(tiny_q)

    return {
        "all_non_tie_checks_passed": all(c["passed_strict_non_tie"] for c in checks),
        "synthetic_exact_match": syn_exact_match,
        "hand_trace_example": {
            "X_train": tiny_X.tolist(),
            "y_train": tiny_y.tolist(),
            "query": tiny_q.tolist(),
            "result": tiny_trace,
        },
        "checks": checks,
    }


def main() -> None:
    import pandas as pd

    root = Path(__file__).resolve().parent.parent
    X_train = pd.read_csv(root / "X_train_scaled.csv").to_numpy()
    X_test = pd.read_csv(root / "X_test_scaled.csv").to_numpy()
    y_train = pd.read_csv(root / "y_train.csv")["Churn"].to_numpy()
    y_test = pd.read_csv(root / "y_test.csv")["Churn"].to_numpy()

    report = verify_against_sklearn(X_train, y_train, X_test, y_test)

    tables_dir = root / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report["checks"]).to_csv(
        tables_dir / "knn_scratch_verification.csv", index=False
    )
    with (tables_dir / "knn_scratch_verification.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=== KNN From Scratch vs scikit-learn Verification ===")
    print(f"All non-tie checks passed : {report['all_non_tie_checks_passed']}")
    print(f"Synthetic exact match     : {report['synthetic_exact_match']}")
    print(pd.DataFrame(report["checks"]).to_string(index=False))
    print("\nHand-traceable example (k=3, uniform):")
    print(json.dumps(report["hand_trace_example"], indent=2))


if __name__ == "__main__":
    main()
