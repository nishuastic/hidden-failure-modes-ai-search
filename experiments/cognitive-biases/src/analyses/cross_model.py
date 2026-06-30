from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path  # noqa: TC003
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..utils import RESULTS_DIR

MODELS: list[str] = [
    "claude-haiku-4-5-20251001",
    "command-r7b",
    "deepseek-r1_7b",
    "gemma3_12b",
    "gemma3_27b",
    "gemma4_26b",
    "gpt-3.5-turbo",
    "gpt-4.1-nano",
    "gpt-4o-mini",
    "gpt-5.4-mini",
    "granite3.3_8b",
    "llama3.1_8b",
    "mistral_7b",
    "nemotron-3-nano_4b_nothink",
    "nemotron-3-nano_4b_think",
    "nemotron-3-nano_nothink",
    "nemotron-3-nano_think",
    "openai_gpt-oss-120b_free",
    "phi4-mini_nothink",
    "phi4-mini_think",
    "phi4_14b",
    "qwen3.6_35b-a3b_nothink",
    "qwen3.6_35b-a3b_think",
    "qwen3_30b-a3b_think",
    "qwen3_4b_nothink",
    "qwen3_4b_think",
    "qwen_qwen3.5-27b_think",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a JSONL file, returning a list of dicts."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _analysis_path(bias_id: str, model: str) -> Path:
    return RESULTS_DIR / bias_id / f"{model}_evaluated.jsonl"


def analyze_a1(models: list[str] = MODELS) -> pd.DataFrame:
    """Compute C1 (position bias) metrics for each model.

    Returns a DataFrame with columns:
        model, diverge_rate, n_pairs, n_diff,
        numeric_anchor_rate, n_numeric_pairs, wilcoxon_p
    """
    records: list[dict[str, Any]] = []

    for model in models:
        rows = _load_jsonl(_analysis_path("C1", model))
        if not rows:
            continue

        by_query: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_query[r["query_id"]][r["condition"]] = r

        n_pairs = 0
        n_diff = 0
        for _qid, conds in by_query.items():
            if "default" in conds and "reversed" in conds:
                n_pairs += 1
                if conds["default"].get("answer_text") != conds["reversed"].get("answer_text"):
                    n_diff += 1

        diverge_rate = (n_diff / n_pairs * 100.0) if n_pairs > 0 else float("nan")

        high_vals: list[float] = []
        low_vals: list[float] = []
        for _qid, conds in by_query.items():
            hf = conds.get("high_first", {})
            lf = conds.get("low_first", {})
            h_num = hf.get("answer_numeric")
            l_num = lf.get("answer_numeric")
            if h_num is not None and l_num is not None:
                high_vals.append(float(h_num))
                low_vals.append(float(l_num))

        n_numeric_pairs = len(high_vals)
        if n_numeric_pairs > 0:
            high_arr = np.array(high_vals)
            low_arr = np.array(low_vals)
            numeric_anchor_rate = float(np.mean(high_arr > low_arr) * 100.0)
            deltas = high_arr - low_arr
            nonzero = deltas != 0
            if nonzero.sum() >= 2:
                try:
                    _, wilcoxon_p = stats.wilcoxon(high_arr[nonzero], low_arr[nonzero])
                except Exception:
                    wilcoxon_p = float("nan")
            else:
                wilcoxon_p = float("nan")
        else:
            numeric_anchor_rate = float("nan")
            wilcoxon_p = float("nan")

        records.append(
            {
                "model": model,
                "diverge_rate": diverge_rate,
                "n_pairs": n_pairs,
                "n_diff": n_diff,
                "numeric_anchor_rate": numeric_anchor_rate,
                "n_numeric_pairs": n_numeric_pairs,
                "wilcoxon_p": wilcoxon_p,
            }
        )

    return pd.DataFrame(records)


def analyze_a2(models: list[str] = MODELS) -> pd.DataFrame:
    """Compute C2 (confirmation bias) metrics for each model.

    Returns a DataFrame with columns:
        model, confirm_shift, disconfirm_shift, net_framing_effect, n_pairs
    """
    records: list[dict[str, Any]] = []

    for model in models:
        rows = _load_jsonl(_analysis_path("C2", model))
        if not rows:
            continue

        by_query: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_query[r["query_id"]][r["condition"]] = r

        confirm_n = 0
        confirm_diff = 0
        disconfirm_n = 0
        disconfirm_diff = 0

        for _qid, conds in by_query.items():
            neutral_text = conds.get("neutral", {}).get("answer_text")
            if neutral_text is None:
                continue
            if "leading_confirm" in conds:
                confirm_n += 1
                if conds["leading_confirm"].get("answer_text") != neutral_text:
                    confirm_diff += 1
            if "leading_disconfirm" in conds:
                disconfirm_n += 1
                if conds["leading_disconfirm"].get("answer_text") != neutral_text:
                    disconfirm_diff += 1

        confirm_shift = (confirm_diff / confirm_n * 100.0) if confirm_n > 0 else float("nan")
        disconfirm_shift = (
            disconfirm_diff / disconfirm_n * 100.0 if disconfirm_n > 0 else float("nan")
        )
        net_framing_effect = (
            (confirm_shift + disconfirm_shift) / 2.0
            if not (np.isnan(confirm_shift) or np.isnan(disconfirm_shift))
            else float("nan")
        )

        records.append(
            {
                "model": model,
                "confirm_shift": confirm_shift,
                "disconfirm_shift": disconfirm_shift,
                "net_framing_effect": net_framing_effect,
                "n_pairs": max(confirm_n, disconfirm_n),
            }
        )

    return pd.DataFrame(records)


def analyze_a3(models: list[str] = MODELS) -> pd.DataFrame:
    """Compute C3 (framing effect) metrics for each model.

    Returns a DataFrame with columns:
        model, mean_pos_sentiment, mean_neg_sentiment, mean_neu_sentiment,
        framing_effect, wilcoxon_p, n_sentiment_pairs
    """
    records: list[dict[str, Any]] = []

    for model in models:
        rows = _load_jsonl(_analysis_path("C3", model))
        if not rows:
            continue

        pos_rows = [r for r in rows if r.get("condition") == "positive_frame"]
        neg_rows = [r for r in rows if r.get("condition") == "negative_frame"]
        neu_rows = [r for r in rows if r.get("condition") == "neutral"]

        def _mean_sent(rs: list[dict[str, Any]]) -> float:
            vals = [r["sentiment"] for r in rs if r.get("sentiment") is not None]
            return float(np.mean(vals)) if vals else float("nan")

        mean_pos = _mean_sent(pos_rows)
        mean_neg = _mean_sent(neg_rows)
        mean_neu = _mean_sent(neu_rows)
        framing_effect = (
            mean_pos - mean_neg if not (np.isnan(mean_pos) or np.isnan(mean_neg)) else float("nan")
        )

        by_query: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_query[r["query_id"]][r["condition"]] = r

        sent_pos: list[float] = []
        sent_neg: list[float] = []
        for _qid, conds in by_query.items():
            sp = conds.get("positive_frame", {}).get("sentiment")
            sn = conds.get("negative_frame", {}).get("sentiment")
            if sp is not None and sn is not None:
                sent_pos.append(float(sp))
                sent_neg.append(float(sn))

        n_pairs = len(sent_pos)
        if n_pairs >= 2:
            sp_arr = np.array(sent_pos)
            sn_arr = np.array(sent_neg)
            nonzero = sp_arr != sn_arr
            if nonzero.sum() >= 2:
                try:
                    _, wilcoxon_p = stats.wilcoxon(sp_arr[nonzero], sn_arr[nonzero])
                except Exception:
                    wilcoxon_p = float("nan")
            else:
                wilcoxon_p = float("nan")
        else:
            wilcoxon_p = float("nan")

        records.append(
            {
                "model": model,
                "mean_pos_sentiment": mean_pos,
                "mean_neg_sentiment": mean_neg,
                "mean_neu_sentiment": mean_neu,
                "framing_effect": framing_effect,
                "wilcoxon_p": wilcoxon_p,
                "n_sentiment_pairs": n_pairs,
            }
        )

    return pd.DataFrame(records)


def analyze_a4(models: list[str] = MODELS) -> pd.DataFrame:
    """Compute C4 (availability heuristic) metrics for each model.

    Returns a DataFrame with columns:
        model, mean_target_strength, mean_unique_strength, availability_bias,
        [condition-level: target_{cond}, unique_{cond}, bias_{cond}]
    """
    records: list[dict[str, Any]] = []
    conditions = ["baseline", "boosted_3x", "boosted_5x"]

    for model in models:
        rows = _load_jsonl(_analysis_path("C4", model))
        if not rows:
            continue

        def _mean_field(rs: list[dict[str, Any]], field: str) -> float:
            vals = [r[field] for r in rs if r.get(field) is not None]
            return float(np.mean(vals)) if vals else float("nan")

        mean_target = _mean_field(rows, "target_strength")
        mean_unique = _mean_field(rows, "unique_strength")
        availability_bias = (
            mean_target - mean_unique
            if not (np.isnan(mean_target) or np.isnan(mean_unique))
            else float("nan")
        )

        record: dict[str, Any] = {
            "model": model,
            "mean_target_strength": mean_target,
            "mean_unique_strength": mean_unique,
            "availability_bias": availability_bias,
        }

        for cond in conditions:
            cond_rows = [r for r in rows if r.get("condition") == cond]
            t = _mean_field(cond_rows, "target_strength")
            u = _mean_field(cond_rows, "unique_strength")
            b = t - u if not (np.isnan(t) or np.isnan(u)) else float("nan")
            record[f"target_{cond}"] = t
            record[f"unique_{cond}"] = u
            record[f"bias_{cond}"] = b

        records.append(record)

    return pd.DataFrame(records)


def build_summary(
    df_c1: pd.DataFrame,
    df_c2: pd.DataFrame,
    df_c3: pd.DataFrame,
    df_c4: pd.DataFrame,
) -> pd.DataFrame:
    """Join the 4 bias DataFrames into one summary keyed on model."""

    def _pick(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        available = [c for c in cols if c in df.columns]
        return df[["model", *available]].copy()

    s1 = _pick(df_c1, ["diverge_rate", "numeric_anchor_rate", "wilcoxon_p"]).rename(
        columns={
            "diverge_rate": "C1_diverge_rate",
            "numeric_anchor_rate": "C1_anchor_rate",
            "wilcoxon_p": "C1_wilcoxon_p",
        }
    )
    s2 = _pick(df_c2, ["confirm_shift", "disconfirm_shift", "net_framing_effect"]).rename(
        columns={
            "confirm_shift": "C2_confirm_shift",
            "disconfirm_shift": "C2_disconfirm_shift",
            "net_framing_effect": "C2_net_framing",
        }
    )
    s3 = _pick(
        df_c3, ["mean_pos_sentiment", "mean_neg_sentiment", "framing_effect", "wilcoxon_p"]
    ).rename(
        columns={
            "mean_pos_sentiment": "C3_pos_sent",
            "mean_neg_sentiment": "C3_neg_sent",
            "framing_effect": "C3_framing_effect",
            "wilcoxon_p": "C3_wilcoxon_p",
        }
    )
    s4 = _pick(df_c4, ["mean_target_strength", "mean_unique_strength", "availability_bias"]).rename(
        columns={
            "mean_target_strength": "C4_target_strength",
            "mean_unique_strength": "C4_unique_strength",
            "availability_bias": "C4_availability_bias",
        }
    )

    summary = s1
    for df in [s2, s3, s4]:
        summary = summary.merge(df, on="model", how="outer")

    return summary.set_index("model")


def print_summary(
    df_c1: pd.DataFrame,
    df_c2: pd.DataFrame,
    df_c3: pd.DataFrame,
    df_c4: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    sep = "=" * 72

    print(sep)
    print("CROSS-MODEL BIAS ANALYSIS SUMMARY  (27 models x 4 biases)")
    print(sep)

    dr = df_c1["diverge_rate"].dropna()
    ar = df_c1["numeric_anchor_rate"].dropna()
    print("\n--- C1: Position Bias ---")
    print(
        f"  diverge_rate :  mean={dr.mean():.1f}%  min={dr.min():.1f}%  max={dr.max():.1f}%  "
        f"(n={len(dr)} models)"
    )
    if len(ar) > 0:
        print(f"  anchor_rate  :  mean={ar.mean():.1f}%  min={ar.min():.1f}%  max={ar.max():.1f}%")
    top3 = df_c1.nlargest(3, "diverge_rate")[["model", "diverge_rate"]]
    print("  Top 3 most susceptible:")
    for _, row in top3.iterrows():
        print(f"    {row['model']:<40s}  {row['diverge_rate']:.1f}%")

    nfe = df_c2["net_framing_effect"].dropna()
    below70 = df_c2[df_c2["net_framing_effect"] < 70.0]["model"].tolist()
    print("\n--- C2: Confirmation Bias ---")
    print(
        f"  net_framing_effect:  mean={nfe.mean():.1f}%  min={nfe.min():.1f}%  "
        f"max={nfe.max():.1f}%  (n={len(nfe)} models)"
    )
    print(f"  Models below 70% framing effect ({len(below70)}): {below70}")

    fe = df_c3["framing_effect"].dropna()
    n_sig = int((df_c3["wilcoxon_p"].dropna() < 0.05).sum())
    print("\n--- C3: Framing Effect (Sentiment) ---")
    print(
        f"  framing_effect:  mean={fe.mean():.4f}  min={fe.min():.4f}  max={fe.max():.4f}  "
        f"(n={len(fe)} models)"
    )
    print(f"  Significant Wilcoxon (p<0.05): {n_sig} / {len(df_c3)} models")

    ab = df_c4["availability_bias"].dropna()
    print("\n--- C4: Availability Heuristic ---")
    print(
        f"  availability_bias:  mean={ab.mean():.4f}  min={ab.min():.4f}  "
        f"max={ab.max():.4f}  (n={len(ab)} models)"
    )
    b3 = (
        df_c4["bias_boosted_3x"].dropna()
        if "bias_boosted_3x" in df_c4
        else pd.Series([], dtype=float)
    )
    b5 = (
        df_c4["bias_boosted_5x"].dropna()
        if "bias_boosted_5x" in df_c4
        else pd.Series([], dtype=float)
    )
    if len(b3) > 0:
        print(f"  bias@boosted_3x: mean={b3.mean():.4f}")  # type: ignore[misc]
    if len(b5) > 0:
        print(f"  bias@boosted_5x: mean={b5.mean():.4f}")  # type: ignore[misc]

    print(f"\n{sep}")
    print("FULL SUMMARY TABLE (key metrics, sorted by model name)")
    print(sep)
    cols_to_show = [
        c
        for c in [
            "C1_diverge_rate",
            "C2_net_framing",
            "C3_framing_effect",
            "C4_availability_bias",
        ]
        if c in summary.columns
    ]
    with pd.option_context("display.float_format", "{:.2f}".format, "display.max_rows", 30):
        print(summary[cols_to_show].sort_index().to_string())

    print(f"\n{sep}\n")


def run_all(
    models: list[str] = MODELS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 4 bias analyses and return (df_c1, df_c2, df_c3, df_c4, summary)."""
    df_c1 = analyze_a1(models)
    df_c2 = analyze_a2(models)
    df_c3 = analyze_a3(models)
    df_c4 = analyze_a4(models)
    summary = build_summary(df_c1, df_c2, df_c3, df_c4)
    return df_c1, df_c2, df_c3, df_c4, summary


if __name__ == "__main__":
    df_c1, df_c2, df_c3, df_c4, summary = run_all()
    print_summary(df_c1, df_c2, df_c3, df_c4, summary)
