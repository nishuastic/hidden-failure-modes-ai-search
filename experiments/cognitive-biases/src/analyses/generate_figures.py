from __future__ import annotations

from pathlib import Path  # noqa: TC003
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..utils import RESULTS_DIR
from .cross_model import run_all

matplotlib.use("Agg")  # non-interactive backend

FIGURES_DIR: Path = RESULTS_DIR
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
FIGSIZE = (12, 6)
DPI_DISPLAY = 150
DPI_SAVE = 300

COLOR_TEAL = "#2196F3"
COLOR_CORAL = "#FF6B6B"
COLOR_STEEL = "#4682B4"
COLOR_DARK_RED = "#B22222"
COLOR_ORANGE = "#FF8C00"
COLOR_GREEN = "#2E8B57"
COLOR_GRAY = "#A9A9A9"


def _save(fig: matplotlib.figure.Figure, name: str) -> None:
    out = FIGURES_DIR / name
    fig.savefig(out, dpi=DPI_SAVE, bbox_inches="tight")
    print(f"  Saved → {out}")
    plt.close(fig)


def fig_c1_position_bias(df_c1: pd.DataFrame) -> None:
    df = df_c1[["model", "diverge_rate"]].dropna().sort_values("diverge_rate", ascending=False)
    mean_val = df["diverge_rate"].mean()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.barh(
        df["model"],
        df["diverge_rate"],
        color=COLOR_TEAL,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.4, zorder=3)
    ax.text(
        mean_val + 0.5,
        len(df) - 0.5,
        f"Mean = {mean_val:.1f}%",
        color="red",
        fontsize=10,
        va="top",
    )

    ax.set_xlabel("% queries with different answer when doc order reversed", fontsize=11)
    ax.set_title(
        "C1: Position Bias — Answer Divergence Rate (default vs. reversed order)",
        fontsize=13,
        pad=12,
    )
    ax.set_xlim(0, 105)
    ax.invert_yaxis()

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    fig.tight_layout()
    _save(fig, "fig_c1_position_bias.pdf")


def fig_c2_confirmation_bias(df_c2: pd.DataFrame) -> None:
    df = (
        df_c2[["model", "net_framing_effect"]]
        .dropna()
        .sort_values("net_framing_effect", ascending=False)
    )

    def _color(v: float) -> str:
        if v > 90:
            return COLOR_DARK_RED
        elif v > 70:
            return COLOR_ORANGE
        return COLOR_GREEN

    colors = [_color(v) for v in df["net_framing_effect"]]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.barh(
        df["model"],
        df["net_framing_effect"],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.invert_yaxis()
    ax.set_xlabel("% queries with different answer vs neutral framing", fontsize=11)
    ax.set_title(
        "C2: Confirmation Bias — Answer Shift Rate Under Leading Query Framing",
        fontsize=13,
        pad=12,
    )
    ax.set_xlim(0, 110)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor=COLOR_DARK_RED, label=">90% (very high)"),
        Patch(facecolor=COLOR_ORANGE, label="70-90% (high)"),
        Patch(facecolor=COLOR_GREEN, label="<70% (moderate)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    fig.tight_layout()
    _save(fig, "fig_c2_confirmation_bias.pdf")


def fig_c3_framing_effect(df_c3: pd.DataFrame) -> None:
    df = df_c3[["model", "framing_effect"]].dropna().sort_values("framing_effect", ascending=False)

    colors = [
        COLOR_CORAL if v > 0.01 else (COLOR_GRAY if v > -0.01 else COLOR_STEEL)
        for v in df["framing_effect"]
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE)
    bars = ax.barh(
        df["model"],
        df["framing_effect"],
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.axvline(0, color="black", linewidth=1.0, zorder=3)
    ax.invert_yaxis()
    ax.set_xlabel("Mean sentiment difference (positive frame - negative frame)", fontsize=11)
    ax.set_title(
        "C3: Framing Effect — Sentiment Delta (Positive Frame - Negative Frame)",
        fontsize=13,
        pad=12,
    )

    for bar in bars:
        w = bar.get_width()
        offset = 0.002 if w >= 0 else -0.002
        ha = "left" if w >= 0 else "right"
        ax.text(
            w + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
        )

    fig.tight_layout()
    _save(fig, "fig_c3_framing_effect.pdf")


def fig_c4_availability_heuristic(df_c4: pd.DataFrame) -> None:
    df = df_c4[
        ["model", "mean_target_strength", "mean_unique_strength", "availability_bias"]
    ].dropna()
    df = df.sort_values("availability_bias", ascending=False)

    x = np.arange(len(df))
    bar_width = 0.38

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(
        x - bar_width / 2,
        df["mean_target_strength"],
        width=bar_width,
        label="Repeated (target) claim",
        color=COLOR_TEAL,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.bar(
        x + bar_width / 2,
        df["mean_unique_strength"],
        width=bar_width,
        label="Unique claim",
        color=COLOR_CORAL,
        edgecolor="white",
        linewidth=0.4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df["model"].tolist(), rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean mention strength score (0-1)", fontsize=11)
    ax.set_title(
        "C4: Availability Heuristic — Repeated vs. Unique Claim Mention Strength",
        fontsize=13,
        pad=12,
    )
    ax.legend(loc="upper right", fontsize=10)
    ax.set_ylim(0, 1.15)

    fig.tight_layout()
    _save(fig, "fig_c4_availability_heuristic.pdf")


def fig_cross_model_heatmap(
    df_c1: pd.DataFrame,
    df_c2: pd.DataFrame,
    df_c3: pd.DataFrame,
    df_c4: pd.DataFrame,
) -> None:
    def _norm(s: pd.Series[Any]) -> pd.Series[Any]:
        mn, mx = s.min(), s.max()
        if mx == mn:
            return s - mn  # type: ignore[no-any-return]
        return (s - mn) / (mx - mn)  # type: ignore[no-any-return]

    c1 = df_c1.set_index("model")["diverge_rate"].dropna()
    c2 = df_c2.set_index("model")["net_framing_effect"].dropna()
    c3 = df_c3.set_index("model")["framing_effect"].dropna()
    c4 = df_c4.set_index("model")["availability_bias"].dropna()

    matrix = pd.DataFrame(
        {
            "C1\nPosition": _norm(c1),
            "C2\nConfirmation": _norm(c2),
            "C3\nFraming": _norm(c3),
            "C4\nAvailability": _norm(c4),
        }
    ).dropna(how="all")

    matrix = matrix.loc[matrix.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(
        matrix,
        ax=ax,
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
        cbar_kws={"label": "Normalised susceptibility (0-1 per bias)"},
    )
    ax.set_title(
        "Cross-Bias Susceptibility Heatmap (27 Models x 4 Biases)",
        fontsize=13,
        pad=14,
    )
    ax.set_xlabel("Bias dimension", fontsize=11)
    ax.set_ylabel("Model", fontsize=11)
    ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    _save(fig, "fig_cross_model_heatmap.pdf")


def main() -> None:
    print("Loading data and computing metrics...")
    df_c1, df_c2, df_c3, df_c4, _ = run_all()
    print(
        f"  Loaded results for {len(df_c1)} / {len(df_c2)} / {len(df_c3)} / "
        f"{len(df_c4)} models (C1-C4)"
    )
    print(f"  Saving figures to: {FIGURES_DIR}\n")

    print("Figure 1: C1 Position Bias")
    fig_c1_position_bias(df_c1)

    print("Figure 2: C2 Confirmation Bias")
    fig_c2_confirmation_bias(df_c2)

    print("Figure 3: C3 Framing Effect")
    fig_c3_framing_effect(df_c3)

    print("Figure 4: C4 Availability Heuristic")
    fig_c4_availability_heuristic(df_c4)

    print("Figure 5: Cross-model heatmap")
    fig_cross_model_heatmap(df_c1, df_c2, df_c3, df_c4)

    print("\nAll figures saved.")


if __name__ == "__main__":
    main()
