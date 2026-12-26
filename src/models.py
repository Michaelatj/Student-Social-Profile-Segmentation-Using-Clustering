"""Definisi model akhir (K-Means pada Exp B2) dan pipeline scikit-learn.

Konfigurasi akhir sesuai models/model_config.json dan Milestone 6-7.
"""
from __future__ import annotations

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.feature_engineering import DomainL2


def build_final_kmeans(
    n_clusters: int = 6,
    n_init: int = 20,
    init: str = "k-means++",
    random_state: int = 42,
) -> KMeans:
    """Bangun estimator K-Means dengan konfigurasi akhir terpilih."""
    return KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        init=init,
        random_state=random_state,
    )


def create_final_pipeline(
    feature_names: list[str],
    n_clusters: int = 6,
    n_init: int = 20,
    init: str = "k-means++",
    random_state: int = 42,
) -> Pipeline:
    """Buat pipeline lengkap: transformasi DomainL2 (Exp B2) + K-Means."""
    return Pipeline(
        steps=[
            ("domain_l2", DomainL2(features=feature_names)),
            (
                "kmeans",
                build_final_kmeans(
                    n_clusters=n_clusters,
                    n_init=n_init,
                    init=init,
                    random_state=random_state,
                ),
            ),
        ]
    )
