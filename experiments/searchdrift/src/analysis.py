from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau

from .utils import SEARCHDRIFT_ROOT, setup_logging

logger = __import__("logging").getLogger(__name__)

DB_PATH = SEARCHDRIFT_ROOT / "data" / "searchdrift.db"
OUT_DIR = SEARCHDRIFT_ROOT / "results"

# Parallel is flagged as degraded from May 7 — excluded from cross-API summary by default
RELIABLE_APIS = {"exa", "linkup", "serper", "tavily"}


def load_results(db_path: Path) -> pd.DataFrame:
    """Load all results from the SQLite DB into a DataFrame."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """
        SELECT
            api,
            query_id,
            query_text,
            query_category,
            date(collected_at) AS cycle_date,
            rank,
            url
        FROM results
        WHERE url IS NOT NULL AND url != ''
        ORDER BY api, query_id, cycle_date, rank
        """,
        conn,
    )
    conn.close()
    logger.info("Loaded %d result rows across %d cycles", len(df), df["cycle_date"].nunique())
    return df


def jaccard(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two URL sets."""
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)


def kendall_tau_urls(urls_a: list[str], urls_b: list[str]) -> float | None:
    """Kendall tau of ranking order for URLs appearing in both result lists.

    Returns None if fewer than 2 URLs are shared (tau undefined).
    """
    shared = [u for u in urls_a if u in urls_b]
    if len(shared) < 2:
        return None
    rank_a = [urls_a.index(u) for u in shared]
    rank_b = [urls_b.index(u) for u in shared]
    tau, _ = kendalltau(rank_a, rank_b)
    return float(tau)


def compute_pairwise_metrics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Jaccard and Kendall tau for each consecutive cycle pair per (api, query).

    Returns (jaccard_df, kendall_df).
    """
    jaccard_rows: list[dict] = []
    kendall_rows: list[dict] = []

    grouped = df.groupby(["api", "query_id"])

    for (api, query_id), grp in grouped:
        category = grp["query_category"].iloc[0]
        cycle_urls: dict[str, list[str]] = {}
        for cycle_date, cgrp in grp.groupby("cycle_date"):
            cycle_urls[str(cycle_date)] = cgrp.sort_values("rank")["url"].tolist()

        available_cycles = sorted(cycle_urls.keys())
        for i in range(len(available_cycles) - 1):
            c1, c2 = available_cycles[i], available_cycles[i + 1]
            urls_a = cycle_urls[c1]
            urls_b = cycle_urls[c2]
            j = jaccard(set(urls_a), set(urls_b))
            tau = kendall_tau_urls(urls_a, urls_b)

            jaccard_rows.append(
                {
                    "api": api,
                    "query_id": query_id,
                    "category": category,
                    "cycle_from": c1,
                    "cycle_to": c2,
                    "jaccard": j,
                }
            )
            if tau is not None:
                kendall_rows.append(
                    {
                        "api": api,
                        "query_id": query_id,
                        "category": category,
                        "cycle_from": c1,
                        "cycle_to": c2,
                        "kendall_tau": tau,
                    }
                )

    return pd.DataFrame(jaccard_rows), pd.DataFrame(kendall_rows)


def compute_summary(jaccard_df: pd.DataFrame, kendall_df: pd.DataFrame) -> pd.DataFrame:
    """Mean Jaccard and Kendall tau per (api, category), reliable APIs only."""
    jac = (
        jaccard_df[jaccard_df["api"].isin(RELIABLE_APIS)]
        .groupby(["api", "category"])["jaccard"]
        .agg(["mean", "std", "count"])
        .rename(columns={"mean": "jaccard_mean", "std": "jaccard_std", "count": "n_pairs"})
    )
    ken = (
        kendall_df[kendall_df["api"].isin(RELIABLE_APIS)]
        .groupby(["api", "category"])["kendall_tau"]
        .agg(["mean", "std"])
        .rename(columns={"mean": "kendall_mean", "std": "kendall_std"})
    )
    summary = jac.join(ken, how="left").reset_index()
    return summary


def format_summary(summary: pd.DataFrame) -> str:
    lines = ["SearchDrift Statistical Summary", "=" * 60, ""]
    for api in sorted(summary["api"].unique()):
        lines.append(f"API: {api}")
        sub = summary[summary["api"] == api].sort_values("category")
        for _, row in sub.iterrows():
            lines.append(
                f"  {row['category']:30s}  "
                f"Jaccard={row['jaccard_mean']:.3f}±{row['jaccard_std']:.3f}  "
                f"KendallTau={row['kendall_mean']:.3f}±{row['kendall_std']:.3f}  "
                f"(n={int(row['n_pairs'])} pairs)"
            )
        lines.append("")
    return "\n".join(lines)


def run(db_path: Path = DB_PATH, out_dir: Path = OUT_DIR) -> None:
    setup_logging()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(db_path)

    logger.info("Computing pairwise Jaccard and Kendall tau...")
    jaccard_df, kendall_df = compute_pairwise_metrics(df)

    jaccard_path = out_dir / "jaccard_by_cycle.csv"
    kendall_path = out_dir / "kendall_by_cycle.csv"
    jaccard_df.to_csv(jaccard_path, index=False)
    kendall_df.to_csv(kendall_path, index=False)
    logger.info("Saved %s (%d rows)", jaccard_path, len(jaccard_df))
    logger.info("Saved %s (%d rows)", kendall_path, len(kendall_df))

    summary = compute_summary(jaccard_df, kendall_df)
    summary_path = out_dir / "drift_summary.csv"
    summary.to_csv(summary_path, index=False)
    logger.info("Saved %s", summary_path)

    txt = format_summary(summary)
    txt_path = out_dir / "drift_summary.txt"
    txt_path.write_text(txt)
    print(txt)


def main() -> None:
    parser = argparse.ArgumentParser(description="SearchDrift statistical analysis")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    run(db_path=args.db, out_dir=args.out)


if __name__ == "__main__":
    main()
