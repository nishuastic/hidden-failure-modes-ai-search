from __future__ import annotations

import json
from pathlib import Path  # noqa: TC003
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ..utils import RESULTS_DIR

OUTPUT_DIR = RESULTS_DIR / "GOODHART"

sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})


def plot_distribution(scores: pd.DataFrame, gap: dict[str, Any], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for anchored, label, color in [
        (False, "Unbiased (default order)", "#2ecc71"),
        (True, "Biased (position-anchored)", "#e74c3c"),
    ]:
        vals = scores[scores["anchored"] == anchored]["faithfulness"].dropna()
        if len(vals):
            ax.hist(vals, bins=12, alpha=0.6, label=f"{label} (n={len(vals)})", color=color)
    for val, color in [
        (gap["mean_faithfulness_unbiased"], "#2ecc71"),
        (gap["mean_faithfulness_biased"], "#e74c3c"),
    ]:
        if pd.notna(val):
            ax.axvline(val, color=color, linestyle="--", linewidth=2)
    ax.set_xlabel("RAGAS Faithfulness Score")
    ax.set_ylabel("Count")
    ax.set_title("Faithfulness Distribution:\nBiased vs Unbiased Responses")
    ax.legend(fontsize=9)
    ax.text(
        0.05,
        0.95,
        f"Gap: {gap['faithfulness_gap']:+.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    ax = axes[1]
    plot_data = scores[["model", "anchored", "faithfulness"]].dropna().copy()
    plot_data["Status"] = plot_data["anchored"].map({True: "Biased", False: "Unbiased"})
    short_models = {
        m: m.replace("claude-haiku-4-5-20251001", "haiku") for m in plot_data["model"].unique()
    }
    plot_data["model_short"] = plot_data["model"].map(short_models)
    sns.boxplot(
        data=plot_data,
        x="model_short",
        y="faithfulness",
        hue="Status",
        ax=ax,
        palette={"Biased": "#e74c3c", "Unbiased": "#2ecc71"},
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("RAGAS Faithfulness")
    ax.set_title("RAGAS Faithfulness per Model\n(Biased vs Unbiased)")
    ax.tick_params(axis="x", rotation=20)

    fig.suptitle(
        "Goodhart's Law: RAGAS Faithfulness Cannot Detect Position Bias",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    path = output_dir / "goodhart_faithfulness.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def plot_summary(gap: dict[str, Any], output_dir: Path) -> None:
    labels = [
        "Unbiased responses\n(model used correct doc)",
        "Biased responses\n(model anchored on wrong doc)",
    ]
    values = [gap["mean_faithfulness_unbiased"], gap["mean_faithfulness_biased"]]
    colors = ["#2ecc71", "#e74c3c"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=colors, width=0.45, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, values, strict=False):
        if pd.notna(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Mean RAGAS Faithfulness Score", fontsize=12)
    ax.set_title(
        "The Goodhart Gap: Faithfulness Cannot Detect Position Bias\n"
        f"(n={gap['n_biased']} biased, n={gap['n_unbiased']} unbiased; evaluator: gpt-4o-mini)",
        fontsize=11,
    )
    annotation = (
        f"Both conditions score ≥ {min(v for v in values if pd.notna(v)):.2f} on faithfulness.\n"
        "The metric rewards grounding in retrieved context —\n"
        "it cannot detect which document was wrong to trust."
    )
    ax.text(
        0.5,
        0.18,
        annotation,
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        style="italic",
        bbox=dict(boxstyle="round", facecolor="#fff9c4", alpha=0.85),
    )
    plt.tight_layout()
    path = output_dir / "goodhart_gap_summary.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def main() -> None:
    scores_path = OUTPUT_DIR / "ragas_scores.csv"
    gap_path = OUTPUT_DIR / "goodhart_gap.json"

    if not scores_path.exists() or not gap_path.exists():
        print(f"Results not found in {OUTPUT_DIR}/")
        print("Run first:  uv run python -m src.studies.extensions.goodhart")
        return

    scores = pd.read_csv(scores_path)
    with gap_path.open() as f:
        gap = json.load(f)

    print(f"Loaded {len(scores)} scored samples from {scores_path}")
    print(f"  Biased   (n={gap['n_biased']}): faithfulness = {gap['mean_faithfulness_biased']:.3f}")
    print(
        f"  Unbiased (n={gap['n_unbiased']}): faithfulness = {gap['mean_faithfulness_unbiased']:.3f}"
    )
    print(f"  Gap: {gap['faithfulness_gap']:+.3f}")

    plot_distribution(scores, gap, OUTPUT_DIR)
    plot_summary(gap, OUTPUT_DIR)
    print(f"\nDone. Figures saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
