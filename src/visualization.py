"""Fungsi visualisasi ringkas untuk prevalensi topik dan profil segmen."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_topic_prevalence(
    df_interest: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot persentase profil yang memiliki kemunculan (> 0) tiap topik minat."""
    prevalence = (df_interest > 0).mean().sort_values(ascending=True) * 100.0

    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(prevalence.index, prevalence.values, color="#4e79a7")
    ax.set_title("Prevalensi Topik Minat (Persentase Profil)")
    ax.set_xlabel("Persentase Profil (%)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_segment_domain_lift(
    domain_lift_df: pd.DataFrame,
    segment_sizes: pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot heatmap lift domain per segmen (kiri) dan proporsi ukuran segmen (kanan)."""
    fig, (ax_heat, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(12, 4.5),
        gridspec_kw={"width_ratios": [1.4, 1.0]},
    )

    sns.heatmap(
        domain_lift_df,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax_heat,
    )
    ax_heat.set_title("Lift domain per segmen")

    sizes_pct = (segment_sizes / segment_sizes.sum()) * 100.0
    ax_bar.barh(sizes_pct.index, sizes_pct.values, color="#4e79a7")
    ax_bar.set_title("Ukuran segmen")
    ax_bar.set_xlabel("% profil aktif")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
