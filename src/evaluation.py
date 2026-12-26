"""Metrik evaluasi clustering untuk proyek Segmentasi Profil Siswa."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def eta2(values, labels) -> float:
    """Porsi variansi total minat yang dijelaskan klaster (bias keaktifan)."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    g = values.mean()
    ss_t = ((values - g) ** 2).sum()
    return float(
        sum(
            (labels == c).sum() * (values[labels == c].mean() - g) ** 2
            for c in np.unique(labels)
        )
        / ss_t
    )


def evaluate_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    total_interests: np.ndarray,
) -> dict[str, float]:
    """Hitung metrik internal utama, ukuran klaster terkecil, dan bias keaktifan."""
    X_arr = np.asarray(X, dtype=float)
    labels_arr = np.asarray(labels)
    _, counts = np.unique(labels_arr, return_counts=True)
    min_cluster_pct = float(counts.min() / len(labels_arr) * 100.0)

    return {
        "silhouette": float(silhouette_score(X_arr, labels_arr)),
        "davies_bouldin": float(davies_bouldin_score(X_arr, labels_arr)),
        "calinski_harabasz": float(calinski_harabasz_score(X_arr, labels_arr)),
        "min_cluster_pct": min_cluster_pct,
        "eta2_total_interests": eta2(total_interests, labels_arr),
    }
