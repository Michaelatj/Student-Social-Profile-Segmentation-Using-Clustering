"""Seleksi fitur unsupervised untuk eksperimen Milestone 3 (Exp C1 dan Exp C2).

Logika lengkap juga dijalankan secara mandiri di
notebooks/milestone_3/m3_feature_engineering_selection.ipynb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def select_by_variance(
    X_raw: pd.DataFrame | np.ndarray,
    feature_names: list[str],
    threshold: float = 0.05,
) -> tuple[list[str], list[str]]:
    """Seleksi fitur berdasarkan variansi ruang log1p (Exp C1).

    Mengembalikan tuple (selected_features, dropped_features).
    """
    X_log1p = np.log1p(np.asarray(X_raw, dtype=float))
    variances = np.var(X_log1p, axis=0)
    selected = [name for name, var in zip(feature_names, variances) if var >= threshold]
    dropped = [name for name, var in zip(feature_names, variances) if var < threshold]
    return selected, dropped


def select_by_prevalence_and_correlation(
    X_raw: pd.DataFrame | np.ndarray,
    feature_names: list[str],
    min_prevalence: float = 0.02,
    min_max_corr: float = 0.15,
) -> tuple[list[str], list[str]]:
    """Seleksi fitur berbasis prevalensi dan korelasi maksimum antarfitur (Exp C2).

    Fitur dibuang jika prevalensi kemunculannya < min_prevalence ATAU
    korelasi absolut maksimumnya dengan fitur lain < min_max_corr.
    """
    X_arr = np.asarray(X_raw, dtype=float)
    X_log1p = np.log1p(X_arr)

    prevalence = (X_arr > 0).mean(axis=0)
    corr_matrix = np.abs(pd.DataFrame(X_log1p, columns=feature_names).corr().to_numpy())
    np.fill_diagonal(corr_matrix, 0.0)
    max_abs_corr = np.nan_to_num(corr_matrix, nan=0.0).max(axis=1)

    selected: list[str] = []
    dropped: list[str] = []
    for name, prev, corr in zip(feature_names, prevalence, max_abs_corr):
        if prev >= min_prevalence and corr >= min_max_corr:
            selected.append(name)
        else:
            dropped.append(name)

    return selected, dropped
