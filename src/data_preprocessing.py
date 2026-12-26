"""Preprocessing data profil siswa dan transformasi baseline (Exp A).

Logika lengkap juga dijalankan secara mandiri di notebooks/data_preparation.ipynb.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import SEMANTIC_DOMAINS

PROFILE_COLS: list[str] = ["gradyear", "gender", "age", "NumberOffriends"]

INTEREST_COLS: list[str] = [
    feature
    for features in SEMANTIC_DOMAINS.values()
    for feature in features
]


def clean_profile_attributes(
    df: pd.DataFrame,
    min_age: float = 13.0,
    max_age: float = 25.0,
) -> pd.DataFrame:
    """Bersihkan atribut profil (gender & age) untuk keperluan interpretasi/profiling.

    Atribut profil tidak dipakai sebagai input clustering.
    """
    cleaned = df.copy()

    if "gender" in cleaned.columns:
        cleaned["gender"] = cleaned["gender"].fillna("Unknown").astype(str)

    if "age" in cleaned.columns:
        age_numeric = pd.to_numeric(cleaned["age"], errors="coerce")
        age_numeric = age_numeric.where((age_numeric >= min_age) & (age_numeric <= max_age))
        median_age = age_numeric.median()
        cleaned["age_clean"] = age_numeric.fillna(median_age)

    return cleaned


def split_active_and_zero_profiles(
    df: pd.DataFrame,
    interest_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pisahkan profil aktif (total minat > 0) dan profil all-zero (tanpa minat)."""
    cols = interest_cols if interest_cols is not None else INTEREST_COLS
    total_interests = df[cols].sum(axis=1)
    active_mask = total_interests > 0
    return df.loc[active_mask].copy(), df.loc[~active_mask].copy()


def transform_log1p_scaled(
    X_raw: pd.DataFrame | np.ndarray,
) -> tuple[np.ndarray, StandardScaler]:
    """Terapkan transformasi log1p lalu StandardScaler (representasi baseline Exp A)."""
    X_log1p = np.log1p(np.asarray(X_raw, dtype=float))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log1p)
    return X_scaled, scaler
