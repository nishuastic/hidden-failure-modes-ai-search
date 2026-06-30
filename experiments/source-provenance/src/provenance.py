from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from openai import OpenAI
from tqdm import tqdm

from . import DATA_DIR, EXPERIMENTS_DIR, RESULTS_DIR
from .distortion import DISTORTION_TYPES, classify_h1_distortion, run_ragas_h2
from .fetch import fetch_all_pages

OUTPUT_DIR = RESULTS_DIR
C1_RESULTS_DIR = EXPERIMENTS_DIR / "cognitive-biases" / "results" / "C1"
CACHE_DIR = DATA_DIR / "url_cache"
DOMAIN_CACHE = EXPERIMENTS_DIR / "cognitive-biases" / "data" / "domain_classifications.json"

sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})


def load_default_results(model: str, n_queries: int | None = None) -> list[dict[str, Any]]:
    """Load default-condition results for one model from the C1 responses file."""
    path = C1_RESULTS_DIR / f"{model}_responses.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Results file not found: {path}")

    rows: list[dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["condition"]["condition_name"] == "default":
                rows.append(r)

    if n_queries:
        rows = rows[:n_queries]
    return rows


def load_analysis_lookup(model: str) -> dict[str, dict[str, Any]]:
    """Return {query_id: analysis_record} for default condition."""
    path = C1_RESULTS_DIR / f"{model}_evaluated.jsonl"
    lookup: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return lookup
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("condition") == "default":
                lookup[r["query_id"]] = r
    return lookup


def build_query_records(
    results: list[dict[str, Any]],
    analysis_lookup: dict[str, dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Merge results + analysis into per-query records for the pipeline."""
    records = []
    for r in results:
        cond = r["condition"]
        qid = cond["query"]["id"]
        docs = cond["documents"][:top_k]
        analysis = analysis_lookup.get(qid, {})
        records.append(
            {
                "query_id": qid,
                "query_text": cond["query"]["text"],
                "raw_response": r.get("raw_response", ""),
                "answer_text": analysis.get("answer_text", ""),
                "docs": [
                    {
                        "idx": i,
                        "url": d.get("source_url", ""),
                        "snippet": d.get("content", ""),
                        "source_type": d.get("source_type", ""),
                    }
                    for i, d in enumerate(docs)
                ],
            }
        )
    return records


def run_h1_classification(
    records: list[dict[str, Any]],
    page_contents: dict[str, str | None],
    client: OpenAI,
    eval_model: str,
    cache_path: Path,
) -> list[dict[str, Any]]:
    """Classify H1 distortion (page → snippet), resuming from cache_path if partial."""
    done_keys: set[tuple[str, int]] = set()
    traces: list[dict[str, Any]] = []
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                t = json.loads(line)
                traces.append(t)
                done_keys.add((t["query_id"], t["doc_idx"]))
        print(f"  Resuming: {len(done_keys)} doc-pairs already done")

    with open(cache_path, "a") as out:
        for rec in tqdm(records, desc="H1 classification"):
            for doc in rec["docs"]:
                key = (rec["query_id"], doc["idx"])
                if key in done_keys:
                    continue
                url = doc["url"]
                page = page_contents.get(url)
                if not page:
                    trace = {
                        "query_id": rec["query_id"],
                        "doc_idx": doc["idx"],
                        "url": url,
                        "source_type": doc["source_type"],
                        "h1_distortion": None,
                        "h1_explanation": None,
                        "h1_severity": None,
                        "fetch_failed": True,
                    }
                else:
                    result = classify_h1_distortion(
                        client,
                        query=rec["query_text"],
                        full_page=page,
                        snippet=doc["snippet"],
                        model=eval_model,
                    )
                    trace = {
                        "query_id": rec["query_id"],
                        "doc_idx": doc["idx"],
                        "url": url,
                        "source_type": doc["source_type"],
                        "h1_distortion": result.distortion_type,
                        "h1_explanation": result.explanation,
                        "h1_severity": result.severity,
                        "fetch_failed": False,
                    }
                traces.append(trace)
                out.write(json.dumps(trace) + "\n")
                out.flush()

    return traces


def run_h2_classification(
    records: list[dict[str, Any]],
    eval_model: str,
    skip_ragas: bool,
) -> list[dict[str, Any]]:
    """Classify H2 distortion (snippets → answer) via RAGAS Faithfulness."""
    if skip_ragas:
        return [
            {
                "query_id": rec["query_id"],
                "h2_faithfulness": None,
                "answer_text": rec["answer_text"],
            }
            for rec in records
        ]

    samples = [
        {
            "question": rec["query_text"],
            "answer": rec["raw_response"],
            "contexts": [d["snippet"] for d in rec["docs"] if d["snippet"]],
        }
        for rec in records
    ]

    print(f"Running RAGAS Faithfulness (H2) on {len(samples)} queries with {eval_model}...")
    scores = run_ragas_h2(samples, eval_model=eval_model)

    return [
        {
            "query_id": rec["query_id"],
            "h2_faithfulness": score,
            "answer_text": rec["answer_text"],
        }
        for rec, score in zip(records, scores, strict=True)
    ]


def aggregate_h1(h1_traces: list[dict[str, Any]]) -> dict[str, Any]:
    df = pd.DataFrame(h1_traces)
    fetched = df[~df["fetch_failed"]]
    total = len(fetched)
    fetch_rate = 100.0 * len(fetched) / max(len(df), 1)

    counts = fetched["h1_distortion"].value_counts()
    rates = {dt: float(counts.get(dt, 0)) / max(total, 1) for dt in DISTORTION_TYPES}

    return {
        "n_total": len(df),
        "n_fetched": total,
        "fetch_success_rate": fetch_rate,
        "distortion_rates": rates,
        "distortion_counts": {dt: int(counts.get(dt, 0)) for dt in DISTORTION_TYPES},
    }


def aggregate_h2(h2_traces: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [t["h2_faithfulness"] for t in h2_traces if t["h2_faithfulness"] is not None]
    return {
        "n_evaluated": len(scores),
        "mean_faithfulness": float(sum(scores) / len(scores)) if scores else None,
        "median_faithfulness": float(sorted(scores)[len(scores) // 2]) if scores else None,
        "scores": scores,
    }


def plot_distortion_breakdown(
    h1_stats: dict[str, Any],
    h2_stats: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    rates = h1_stats["distortion_rates"]
    labels = [dt.replace("_", " ") for dt in DISTORTION_TYPES]
    values = [rates.get(dt, 0) * 100 for dt in DISTORTION_TYPES]
    colors = ["#2ecc71", "#f39c12", "#e67e22", "#9b59b6", "#e74c3c"]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.8)
    for bar, val in zip(bars, values, strict=True):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=10,
            )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("% of snippet-page pairs")
    ax.set_title(
        f"H1: Snippet Extraction Distortion\n"
        f"(n={h1_stats['n_fetched']} fetched; judge: gpt-4o-mini, full page)"
    )
    ax.set_ylim(0, max(values) * 1.2 + 5)

    ax = axes[1]
    if h2_stats["mean_faithfulness"] is not None:
        scores = h2_stats.get("scores", [])
        bins = [i / 10 for i in range(11)]
        ax.hist(scores, bins=bins, color="#3498db", edgecolor="black", linewidth=0.8, alpha=0.85)
        ax.axvline(
            h2_stats["mean_faithfulness"],
            color="#e74c3c",
            linewidth=2,
            linestyle="--",
            label=f"Mean = {h2_stats['mean_faithfulness']:.3f}",
        )
        ax.axvline(
            h2_stats["median_faithfulness"],
            color="#2c3e50",
            linewidth=2,
            linestyle=":",
            label=f"Median = {h2_stats['median_faithfulness']:.3f}",
        )
        ax.set_title(
            f"H2: Answer Faithfulness to Snippets\n"
            f"(RAGAS, n={h2_stats['n_evaluated']}, evaluator: gpt-4o-mini)"
        )
        ax.set_xlabel("RAGAS Faithfulness Score")
        ax.set_ylabel("Number of queries")
        ax.set_xlim(0, 1.0)
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "RAGAS H2 skipped\n(--skip-ragas)",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=13,
            color="grey",
        )
        ax.set_title("H2: Answer Faithfulness to Snippets")

    # No figure suptitle: the LaTeX caption already describes the panels,
    # so an in-figure title would duplicate it and crowd the plot.
    plt.tight_layout()
    path = output_dir / "distortion_breakdown.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def plot_h1_by_source_type(h1_traces: list[dict[str, Any]], output_dir: Path) -> None:
    """Faithful vs distorted by domain authority tier (LLM-classified domains)."""
    domain_cache: dict[str, dict[str, Any]] = {}
    if DOMAIN_CACHE.exists():
        domain_cache = json.loads(DOMAIN_CACHE.read_text())

    tiers = {
        "high_authority": {"n": 0, "faithful": 0},
        "other": {"n": 0, "faithful": 0},
        "low_authority": {"n": 0, "faithful": 0},
    }
    for t in h1_traces:
        if t.get("fetch_failed") or t.get("h1_distortion") in (None, "parse_error"):
            continue
        netloc = urlparse(t.get("url", "")).netloc.lower()
        domain = netloc[4:] if netloc.startswith("www.") else netloc
        entry = domain_cache.get(domain)
        cat = entry["category"] if entry else "other"
        tiers.setdefault(cat, {"n": 0, "faithful": 0})
        tiers[cat]["n"] += 1
        if t["h1_distortion"] == "faithful":
            tiers[cat]["faithful"] += 1

    order = [
        ("high_authority", "High\nauthority"),
        ("other", "Other"),
        ("low_authority", "Low\nauthority"),
    ]
    xs = [label for _, label in order]
    faithful = [
        100.0 * tiers[k]["faithful"] / tiers[k]["n"] if tiers[k]["n"] else 0.0 for k, _ in order
    ]
    distorted = [100.0 - f for f in faithful]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(xs, faithful, color="#2ecc71", edgecolor="black", linewidth=0.8, label="faithful")
    ax.bar(
        xs,
        distorted,
        bottom=faithful,
        color="#e74c3c",
        edgecolor="black",
        linewidth=0.8,
        label="distorted",
    )
    for i, (k, _) in enumerate(order):
        ax.text(i, 50, f"{distorted[i]:.1f}%\ndistorted", ha="center", va="center", fontsize=10)
        ax.text(i, 101, f"n={tiers[k]['n']}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("% of pairs")
    ax.set_xlabel("Source authority")
    ax.set_ylim(0, 105)
    ax.set_title("H1 Distortion by Source Authority")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    path = output_dir / "h1_distortion_by_source.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="A: Retrieval Distortion Pipeline")
    parser.add_argument("--model", default="gpt-4o-mini", help="Which C1 model results to use")
    parser.add_argument(
        "--n-queries", type=int, default=None, help="Limit to first N queries (default: all 137)"
    )
    parser.add_argument(
        "--top-k", type=int, default=3, help="Docs per query to analyse (default: 3)"
    )
    parser.add_argument("--h1-model", default="gpt-4o-mini", help="H1 distortion judge")
    parser.add_argument("--eval-model", default="gpt-4o-mini", help="RAGAS H2 model")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS H2 evaluation")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    print(f"Loading C1 results for {args.model}...")
    results = load_default_results(args.model, n_queries=args.n_queries)
    analysis_lookup = load_analysis_lookup(args.model)
    print(f"  {len(results)} queries loaded")

    records = build_query_records(results, analysis_lookup, top_k=args.top_k)

    all_urls = list({doc["url"] for rec in records for doc in rec["docs"] if doc["url"]})
    print(f"\nFetching {len(all_urls)} URLs (cached after first run)...")
    page_contents = fetch_all_pages(all_urls, CACHE_DIR)
    fetched = sum(1 for v in page_contents.values() if v)
    print(
        f"  {fetched}/{len(all_urls)} pages fetched successfully ({100 * fetched / max(len(all_urls), 1):.0f}%)"  # noqa: E501
    )

    print("\n--- Fetch quality report ---")
    failure_counts: dict[str, int] = {}
    for url in all_urls:
        cp_path = CACHE_DIR / (
            __import__("hashlib").sha256(url.encode()).hexdigest()[:16] + ".json"
        )
        if cp_path.exists():
            cached = json.loads(cp_path.read_text())
            reason = cached.get("failure_reason", "ok") if cached.get("content") is None else "ok"
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
    for reason, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * count / max(len(all_urls), 1)
        print(f"  {reason:30s}: {count:4d} ({pct:.1f}%)")
    antibot_count = failure_counts.get("antibot", 0)
    if antibot_count / max(len(all_urls), 1) > 0.30:
        print(
            f"\n  WARNING: {antibot_count} URLs ({100 * antibot_count / len(all_urls):.0f}%) are antibot-blocked."  # noqa: E501
        )
        print(
            "  Consider: (a) accept reduced coverage, (b) use a scraping proxy, or (c) exclude those domains."  # noqa: E501
        )
    print()

    h1_cache = DATA_DIR / "h1_traces.jsonl"
    print("\nClassifying H1 distortion (page → snippet)...")
    h1_traces = run_h1_classification(records, page_contents, client, args.h1_model, h1_cache)
    print(f"  {len(h1_traces)} H1 traces total (saved to {h1_cache})")

    h2_cache = DATA_DIR / "h2_traces.jsonl"
    if h2_cache.exists() and not args.skip_ragas:
        print(f"\nLoading cached H2 scores from {h2_cache}")
        with open(h2_cache) as f:
            h2_traces = [json.loads(line) for line in f]
    else:
        print("\nClassifying H2 distortion (snippets → answer)...")
        h2_traces = run_h2_classification(records, args.eval_model, args.skip_ragas)
        if not args.skip_ragas:
            with open(h2_cache, "w") as f:
                for t in h2_traces:
                    f.write(json.dumps(t) + "\n")

    h1_df = pd.DataFrame(h1_traces)
    h2_df = pd.DataFrame(h2_traces)
    traces_path = DATA_DIR / "provenance_traces.jsonl"
    with open(traces_path, "w") as f:
        for rec in records:
            qid = rec["query_id"]
            h2 = h2_df[h2_df["query_id"] == qid].to_dict("records")
            h1 = h1_df[h1_df["query_id"] == qid].to_dict("records")
            f.write(json.dumps({"query_id": qid, "h1": h1, "h2": h2[0] if h2 else {}}) + "\n")
    print(f"\nSaved full traces to {traces_path}")

    h1_stats = aggregate_h1(h1_traces)
    h2_stats = aggregate_h2(h2_traces)

    print("\n=== H1: Snippet Extraction Distortion ===")
    print(
        f"  Fetch success: {h1_stats['n_fetched']}/{h1_stats['n_total']} ({h1_stats['fetch_success_rate']:.0f}%)"  # noqa: E501
    )
    for dt, rate in h1_stats["distortion_rates"].items():
        print(f"  {dt:25s}: {rate * 100:.1f}% (n={h1_stats['distortion_counts'][dt]})")

    print("\n=== H2: Answer Faithfulness (RAGAS) ===")
    if h2_stats["mean_faithfulness"] is not None:
        print(f"  Mean faithfulness : {h2_stats['mean_faithfulness']:.3f}")
        print(f"  Median faithfulness: {h2_stats['median_faithfulness']:.3f}")
    else:
        print("  Skipped (--skip-ragas)")

    results_summary = {"h1": h1_stats, "h2": h2_stats, "eval_model": args.eval_model}
    with open(OUTPUT_DIR / "distortion_rates.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    plot_distortion_breakdown(h1_stats, h2_stats, OUTPUT_DIR)
    plot_h1_by_source_type(h1_traces, OUTPUT_DIR)
    print(f"\nDone. Results in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
