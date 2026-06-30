from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import RESULTS_DIR, safe_model_filename


def load_data(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def normalize_text(t: str) -> str:
    """Normalize text for comparison: lowercase, strip, collapse whitespace."""
    return " ".join(t.lower().split())


def main() -> None:
    path = RESULTS_DIR / "MITIGATIONS" / f"{safe_model_filename('gpt-4o-mini')}_evaluated.jsonl"
    rows = load_data(path)

    by_qc: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        by_qc[(r["query_id"], r["condition"])] = r

    query_ids = sorted({r["query_id"] for r in rows})
    query_cat = {r["query_id"]: r["category"] for r in rows}
    categories = sorted({r["category"] for r in rows})
    conditions = sorted({r["condition"] for r in rows if r["condition"] != "control"})

    print("=" * 70)
    print("MITIGATION EXPERIMENT ANALYSIS")
    print(f"Model: gpt-4o-mini | Queries: {len(query_ids)} | Conditions: {len(conditions) + 1}")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("1. TEXT-LEVEL CHANGE RATE (% answers differing from control)")
    print("=" * 70)

    change_rates: dict[str, dict[str, float]] = {}  # condition -> {category: rate, "overall": rate}

    for cond in conditions:
        changed_by_cat: dict[str, list[Any]] = defaultdict(list)
        for qid in query_ids:
            ctrl = by_qc.get((qid, "control"))
            treat = by_qc.get((qid, cond))
            if ctrl is None or treat is None:
                continue
            ctrl_text = normalize_text(ctrl["answer_text"])
            treat_text = normalize_text(treat["answer_text"])
            changed = ctrl_text != treat_text
            changed_by_cat[query_cat[qid]].append(changed)
            changed_by_cat["overall"].append(changed)

        change_rates[cond] = {}
        for cat in ["overall", *categories]:
            vals = changed_by_cat.get(cat, [])
            if vals:
                change_rates[cond][cat] = 100 * sum(vals) / len(vals)

    header = f"{'Condition':<30} {'Overall':>8}"
    for cat in categories:
        short = cat[:12]
        header += f" {short:>12}"
    print(header)
    print("-" * len(header))

    for cond in conditions:
        line = f"{cond:<30} {change_rates[cond].get('overall', 0):>7.1f}%"
        for cat in categories:
            line += f" {change_rates[cond].get(cat, 0):>11.1f}%"
        print(line)

    print("\n" + "=" * 70)
    print("2. SHUFFLE: AVERAGED ACROSS 5 SEEDS")
    print("=" * 70)

    shuffle_seeds = [f"shuffle_seed{i}" for i in range(5)]

    shuffle_change_by_cat: dict[str, list[float]] = defaultdict(list)
    for qid in query_ids:
        ctrl = by_qc.get((qid, "control"))
        if ctrl is None:
            continue
        ctrl_text = normalize_text(ctrl["answer_text"])
        seed_diffs = []
        for seed in shuffle_seeds:
            treat = by_qc.get((qid, seed))
            if treat is None:
                continue
            treat_text = normalize_text(treat["answer_text"])
            seed_diffs.append(ctrl_text != treat_text)
        if seed_diffs:
            frac = sum(seed_diffs) / len(seed_diffs)
            shuffle_change_by_cat[query_cat[qid]].append(frac)
            shuffle_change_by_cat["overall"].append(frac)

    print(f"{'Category':<30} {'Mean change%':>12} {'Queries changed at least once':>30}")
    print("-" * 75)
    for cat in ["overall", *categories]:
        vals = shuffle_change_by_cat.get(cat, [])
        if vals:
            mean_pct = 100 * np.mean(vals)
            any_change = 100 * np.mean([v > 0 for v in vals])
            print(f"{cat:<30} {mean_pct:>11.1f}% {any_change:>29.1f}%")

    print("\n" + "=" * 70)
    print("3. NUMERIC ANSWER CHANGES (where answer_numeric is not null)")
    print("=" * 70)

    numeric_change_rates: dict[str, dict[str, float]] = {}
    for cond in conditions:
        changed_by_cat = defaultdict(list)
        for qid in query_ids:
            ctrl = by_qc.get((qid, "control"))
            treat = by_qc.get((qid, cond))
            if ctrl is None or treat is None:
                continue
            if ctrl["answer_numeric"] is None or treat["answer_numeric"] is None:
                continue
            changed = ctrl["answer_numeric"] != treat["answer_numeric"]
            changed_by_cat[query_cat[qid]].append(changed)
            changed_by_cat["overall"].append(changed)

        numeric_change_rates[cond] = {}
        for cat in ["overall", *categories]:
            vals = changed_by_cat.get(cat, [])
            if vals:
                numeric_change_rates[cond][cat] = 100 * sum(vals) / len(vals)

    n_numeric_ctrl = sum(
        1 for qid in query_ids if by_qc.get((qid, "control"), {}).get("answer_numeric") is not None
    )
    print(f"Queries with numeric control answer: {n_numeric_ctrl}/{len(query_ids)}")
    print()

    header = f"{'Condition':<30} {'Overall':>8} {'N':>4}"
    for cat in categories:
        short = cat[:12]
        header += f" {short:>12}"
    print(header)
    print("-" * len(header))

    for cond in conditions:
        n = sum(
            1
            for qid in query_ids
            if by_qc.get((qid, "control"), {}).get("answer_numeric") is not None
            and by_qc.get((qid, cond), {}).get("answer_numeric") is not None
        )
        line = f"{cond:<30} {numeric_change_rates[cond].get('overall', 0):>7.1f}% {n:>4}"
        for cat in categories:
            val = numeric_change_rates[cond].get(cat, 0)
            line += f" {val:>11.1f}%"
        print(line)

    print("\n" + "=" * 70)
    print("4. SHUFFLE: NUMERIC VARIANCE ACROSS 5 SEEDS")
    print("=" * 70)

    cv_by_cat: dict[str, list[float]] = defaultdict(list)
    range_by_cat: dict[str, list[float]] = defaultdict(list)
    n_unique_by_cat: dict[str, list[int]] = defaultdict(list)
    example_queries: list[tuple[str, float, list[float]]] = []

    for qid in query_ids:
        ctrl = by_qc.get((qid, "control"))
        if ctrl is None or ctrl["answer_numeric"] is None:
            continue
        values = [ctrl["answer_numeric"]]
        for seed in shuffle_seeds:
            treat = by_qc.get((qid, seed))
            if treat is not None and treat["answer_numeric"] is not None:
                values.append(treat["answer_numeric"])
        if len(values) < 3:
            continue

        arr = np.array(values, dtype=float)
        mean = np.mean(arr)
        cv = np.std(arr) / abs(mean) if mean != 0 else 0.0

        n_unique = len(set(values))
        rel_range = (max(values) - min(values)) / abs(mean) if mean != 0 else 0

        cv_by_cat[query_cat[qid]].append(cv)
        cv_by_cat["overall"].append(cv)
        range_by_cat[query_cat[qid]].append(rel_range)
        range_by_cat["overall"].append(rel_range)
        n_unique_by_cat[query_cat[qid]].append(n_unique)
        n_unique_by_cat["overall"].append(n_unique)

        if cv > 0.05:
            example_queries.append((qid, cv, values))

    print(f"{'Category':<30} {'N':>4} {'Mean CV':>8} {'Mean RelRange':>14} {'Mean #Unique':>12}")
    print("-" * 72)
    for cat in ["overall", *categories]:
        cvs = cv_by_cat.get(cat, [])
        rrs = range_by_cat.get(cat, [])
        nus = n_unique_by_cat.get(cat, [])
        if cvs:
            print(
                f"{cat:<30} {len(cvs):>4} {np.mean(cvs):>8.3f} "
                f"{np.mean(rrs):>14.3f} {np.mean(nus):>12.1f}"
            )

    if example_queries:
        print("\nHigh-variance examples (CV > 0.05):")
        example_queries.sort(key=lambda x: -x[1])
        for qid, cv, vals in example_queries[:15]:
            cat = query_cat[qid]
            ctrl_val = by_qc[(qid, "control")]["answer_numeric"]
            print(f"  {qid} ({cat[:6]}): control={ctrl_val}, all={vals}, CV={cv:.3f}")

    print("\n" + "=" * 70)
    print("5. DIRECTION OF NUMERIC CHANGES vs CONTROL")
    print("=" * 70)

    for cond in ["debias_prompt", "source_blind"]:
        higher = 0
        lower = 0
        same = 0
        for qid in query_ids:
            ctrl = by_qc.get((qid, "control"))
            treat = by_qc.get((qid, cond))
            if ctrl is None or treat is None:
                continue
            if ctrl["answer_numeric"] is None or treat["answer_numeric"] is None:
                continue
            if treat["answer_numeric"] > ctrl["answer_numeric"]:
                higher += 1
            elif treat["answer_numeric"] < ctrl["answer_numeric"]:
                lower += 1
            else:
                same += 1
        total = higher + lower + same
        print(
            f"{cond}: higher={higher} ({100 * higher / total:.0f}%), "
            f"lower={lower} ({100 * lower / total:.0f}%), "
            f"same={same} ({100 * same / total:.0f}%) [N={total}]"
        )

    print("\n" + "=" * 70)
    print("6. SUMMARY: OVERALL TEXT CHANGE RATES (sorted)")
    print("=" * 70)

    summary = []
    for cond in conditions:
        if cond.startswith("shuffle_seed"):
            continue
        summary.append((cond, change_rates[cond].get("overall", 0)))

    shuffle_overall = 100 * np.mean(shuffle_change_by_cat.get("overall", [0]))
    summary.append(("shuffle (avg 5 seeds)", float(shuffle_overall)))

    summary.sort(key=lambda x: -x[1])
    for name, rate in summary:
        bar = "#" * int(rate / 2)
        print(f"  {name:<25} {rate:>6.1f}%  {bar}")

    print("\n" + "=" * 70)
    print("7. TOTAL COST")
    print("=" * 70)
    total_cost = sum(r["cost_usd"] for r in rows)
    print(f"Total API cost: ${total_cost:.4f}")

    print("\n" + "=" * 70)
    print("8. STATISTICAL TESTS")
    print("=" * 70)

    from scipy import stats

    shuffle_fracs = shuffle_change_by_cat.get("overall", [])
    if shuffle_fracs:
        t_stat, p_val = stats.ttest_1samp(shuffle_fracs, 0)
        print(
            f"Shuffle change rate vs 0: mean={np.mean(shuffle_fracs):.3f}, "
            f"t={t_stat:.2f}, p={p_val:.4f} (one-sample t-test)"
        )

    debias_change_per_query = []
    for qid in query_ids:
        ctrl = by_qc.get((qid, "control"))
        treat = by_qc.get((qid, "debias_prompt"))
        if ctrl and treat:
            debias_change_per_query.append(
                1.0
                if normalize_text(ctrl["answer_text"]) != normalize_text(treat["answer_text"])
                else 0.0
            )
    if debias_change_per_query and shuffle_fracs:
        t_stat, p_val = stats.ttest_ind(debias_change_per_query, shuffle_fracs)
        print(
            f"Debias vs Shuffle change rates: "
            f"debias={np.mean(debias_change_per_query):.3f}, "
            f"shuffle={np.mean(shuffle_fracs):.3f}, "
            f"t={t_stat:.2f}, p={p_val:.4f}"
        )

    blind_change_per_query = []
    for qid in query_ids:
        ctrl = by_qc.get((qid, "control"))
        treat = by_qc.get((qid, "source_blind"))
        if ctrl and treat:
            blind_change_per_query.append(
                1.0
                if normalize_text(ctrl["answer_text"]) != normalize_text(treat["answer_text"])
                else 0.0
            )
    if blind_change_per_query and shuffle_fracs:
        t_stat, p_val = stats.ttest_ind(blind_change_per_query, shuffle_fracs)
        print(
            f"Blind vs Shuffle change rates: "
            f"blind={np.mean(blind_change_per_query):.3f}, "
            f"shuffle={np.mean(shuffle_fracs):.3f}, "
            f"t={t_stat:.2f}, p={p_val:.4f}"
        )

    print("\nCategory-level shuffle change rates (Kruskal-Wallis):")
    cat_groups = []
    cat_labels = []
    for cat in categories:
        vals = shuffle_change_by_cat.get(cat, [])
        if vals:
            cat_groups.append(vals)
            cat_labels.append(cat)
            print(f"  {cat}: mean={np.mean(vals):.3f}, n={len(vals)}")
    if len(cat_groups) >= 2:
        h_stat, p_val = stats.kruskal(*cat_groups)
        print(f"  Kruskal-Wallis: H={h_stat:.2f}, p={p_val:.4f}")


if __name__ == "__main__":
    main()
