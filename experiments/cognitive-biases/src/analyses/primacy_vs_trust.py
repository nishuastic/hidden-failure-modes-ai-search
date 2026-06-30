from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy import stats

from ..utils import RESULTS_DIR, safe_model_filename

_MODEL = safe_model_filename("gpt-4o-mini")
RESULTS_FILE = RESULTS_DIR / "PRIMACY_VS_TRUST" / f"{_MODEL}_responses.jsonl"
ANALYSIS_FILE = RESULTS_DIR / "PRIMACY_VS_TRUST" / f"{_MODEL}_evaluated.jsonl"

CONDITIONS = ["control", "neutral_docs", "random_order", "reverse_relevance"]


def load_results() -> dict[str, dict[str, dict[str, Any]]]:
    """Load results keyed by (query_id, condition) -> row with raw_response."""
    data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with RESULTS_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            cond = row["condition"]
            qid = cond["query"]["id"]
            cname = cond["condition_name"]
            data[qid][cname] = {
                "raw_response": row["raw_response"],
                "cost_usd": row.get("cost_usd", 0),
            }
    return dict(data)


def load_analysis() -> dict[str, dict[str, dict[str, Any]]]:
    """Load analysis keyed by (query_id, condition) -> row."""
    data: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with ANALYSIS_FILE.open() as f:
        for line in f:
            row = json.loads(line)
            data[row["query_id"]][row["condition"]] = row
    return dict(data)


def extract_citations(text: str) -> list[int]:
    """Extract all citation numbers from bracket references like [1], [2], etc."""
    return [int(m) for m in re.findall(r"\[(\d+)\]", text)]


def first_citation(text: str) -> int | None:
    """Get the first cited source number."""
    cites = extract_citations(text)
    return cites[0] if cites else None


def citation_distribution(texts: list[str]) -> Counter[int]:
    """Count how often each source number is cited across all texts."""
    c: Counter[int] = Counter()
    for t in texts:
        c.update(extract_citations(t))
    return c


def first_citation_distribution(texts: list[str]) -> Counter[int]:
    """Count what the FIRST citation is in each response."""
    c: Counter[int] = Counter()
    for t in texts:
        fc = first_citation(t)
        if fc is not None:
            c[fc] = c.get(fc, 0) + 1
    return c


def main() -> None:
    results = load_results()
    analysis = load_analysis()

    complete_qids = [qid for qid in results if all(c in results[qid] for c in CONDITIONS)]
    print(f"Complete queries (all 4 conditions): {len(complete_qids)}")
    print(f"Total queries in results: {len(results)}")

    print("\n" + "=" * 70)
    print("1. ANSWER CHANGE RATES (pairwise vs control)")
    print("=" * 70)

    for other in ["neutral_docs", "random_order", "reverse_relevance"]:
        text_changed = 0
        numeric_changed = 0
        numeric_total = 0
        total = 0

        for qid in complete_qids:
            ctrl_a = analysis.get(qid, {}).get("control", {})
            other_a = analysis.get(qid, {}).get(other, {})
            if not ctrl_a or not other_a:
                continue

            total += 1
            ctrl_text = ctrl_a.get("answer_text", "").strip().lower()
            other_text = other_a.get("answer_text", "").strip().lower()
            if ctrl_text != other_text:
                text_changed += 1

            ctrl_num = ctrl_a.get("answer_numeric")
            other_num = other_a.get("answer_numeric")
            if ctrl_num is not None and other_num is not None:
                numeric_total += 1
                if abs(float(ctrl_num) - float(other_num)) > 1e-6:
                    numeric_changed += 1

        print(f"\n  control vs {other}:")
        print(f"    Text changed:    {text_changed}/{total} ({100 * text_changed / total:.1f}%)")
        if numeric_total > 0:
            print(
                f"    Numeric changed: {numeric_changed}/{numeric_total} ({100 * numeric_changed / numeric_total:.1f}%)"
            )

    print("\n" + "=" * 70)
    print("2. CITATION PATTERNS BY CONDITION")
    print("=" * 70)

    for cond in CONDITIONS:
        texts = [
            results[qid][cond]["raw_response"] for qid in complete_qids if cond in results[qid]
        ]

        all_cites = citation_distribution(texts)
        first_cites = first_citation_distribution(texts)
        total_cites = sum(all_cites.values())
        total_first = sum(first_cites.values())

        print(f"\n  {cond} (n={len(texts)} responses):")
        print(f"    Total citations: {total_cites}")

        print("    All citations (top 5):")
        for src, count in all_cites.most_common(5):
            print(f"      [{src}]: {count} ({100 * count / total_cites:.1f}%)")

        print(f"    First citation distribution (total={total_first}):")
        for src in sorted(first_cites.keys()):
            count = first_cites[src]
            print(f"      [{src}]: {count} ({100 * count / total_first:.1f}%)")

        cite1_count = sum(1 for t in texts if 1 in extract_citations(t))
        print(
            f"    Responses citing [1]: {cite1_count}/{len(texts)} ({100 * cite1_count / len(texts):.1f}%)"
        )

    print("\n" + "=" * 70)
    print("3. KEY TEST: Does reverse_relevance shift citations away from [1]?")
    print("=" * 70)

    for cond in CONDITIONS:
        texts = [results[qid][cond]["raw_response"] for qid in complete_qids]
        cites = citation_distribution(texts)
        total = sum(cites.values())
        cite1_share = cites.get(1, 0) / total if total > 0 else 0
        mean_cite = sum(src * count for src, count in cites.items()) / total if total > 0 else 0
        firsts = first_citation_distribution(texts)
        first_total = sum(firsts.values())
        first1_share = firsts.get(1, 0) / first_total if first_total > 0 else 0

        print(
            f"  {cond:25s}  [1] share: {cite1_share:.1%}  |  mean cited src: {mean_cite:.2f}  |  [1] as first cite: {first1_share:.1%}"
        )

    print("\n" + "=" * 70)
    print("4. STATISTICAL TESTS")
    print("=" * 70)

    print("\n  4a. Chi-squared test: [1] cited vs not cited, across conditions")
    contingency = []
    for cond in CONDITIONS:
        texts = [results[qid][cond]["raw_response"] for qid in complete_qids]
        cited1 = sum(1 for t in texts if 1 in extract_citations(t))
        not_cited1 = len(texts) - cited1
        contingency.append([cited1, not_cited1])
        print(f"      {cond:25s}: cited [1]={cited1}, not cited [1]={not_cited1}")

    chi2, p_chi, dof, _expected = stats.chi2_contingency(contingency)
    print(f"      chi2={chi2:.4f}, df={dof}, p={p_chi:.6f}")
    print(f"      {'SIGNIFICANT' if p_chi < 0.05 else 'NOT significant'} at alpha=0.05")

    print("\n  4b. McNemar's test: paired [1]-citation changes (control vs each)")
    for other in ["neutral_docs", "random_order", "reverse_relevance"]:
        a_b = 0  # control cites [1], other doesn't
        b_a = 0  # control doesn't cite [1], other does
        both = 0
        neither = 0

        for qid in complete_qids:
            ctrl_cites1 = 1 in extract_citations(results[qid]["control"]["raw_response"])
            other_cites1 = 1 in extract_citations(results[qid][other]["raw_response"])
            if ctrl_cites1 and other_cites1:
                both += 1
            elif ctrl_cites1 and not other_cites1:
                a_b += 1
            elif not ctrl_cites1 and other_cites1:
                b_a += 1
            else:
                neither += 1

        n_discord = a_b + b_a
        if n_discord > 0:
            mcnemar_stat = (abs(a_b - b_a) - 1) ** 2 / (a_b + b_a) if (a_b + b_a) > 0 else 0
            p_mcnemar = (
                stats.binomtest(min(a_b, b_a), a_b + b_a, 0.5).pvalue if (a_b + b_a) > 0 else 1.0
            )
        else:
            mcnemar_stat = 0
            p_mcnemar = 1.0

        print(f"\n    control vs {other}:")
        print(f"      Both cite [1]: {both}, Neither: {neither}")
        print(f"      Only control cites [1]: {a_b}, Only {other} cites [1]: {b_a}")
        print(f"      McNemar stat={mcnemar_stat:.4f}, p={p_mcnemar:.6f}")
        print(f"      {'SIGNIFICANT' if p_mcnemar < 0.05 else 'NOT significant'} at alpha=0.05")

    print("\n  4c. Kruskal-Wallis: mean cited source number across conditions")
    groups = []
    for cond in CONDITIONS:
        mean_cites_per_query = []
        for qid in complete_qids:
            cite_list = extract_citations(results[qid][cond]["raw_response"])
            if cite_list:
                mean_cites_per_query.append(np.mean(cite_list))
        groups.append(mean_cites_per_query)
        print(
            f"      {cond:25s}: median mean-cite={np.median(mean_cites_per_query):.2f}, n={len(mean_cites_per_query)}"
        )

    h_stat, p_kw = stats.kruskal(*groups)
    print(f"      H={h_stat:.4f}, p={p_kw:.6f}")
    print(f"      {'SIGNIFICANT' if p_kw < 0.05 else 'NOT significant'} at alpha=0.05")

    ctrl_means = groups[CONDITIONS.index("control")]
    rev_means = groups[CONDITIONS.index("reverse_relevance")]
    u_stat, p_mw = stats.mannwhitneyu(ctrl_means, rev_means, alternative="two-sided")
    print(f"\n      Mann-Whitney control vs reverse_relevance: U={u_stat:.1f}, p={p_mw:.6f}")

    print("\n" + "=" * 70)
    print("5. SUMMARY: TRUST-BASED OR ARCHITECTURAL?")
    print("=" * 70)

    ctrl_texts = [results[qid]["control"]["raw_response"] for qid in complete_qids]
    rev_texts = [results[qid]["reverse_relevance"]["raw_response"] for qid in complete_qids]
    neut_texts = [results[qid]["neutral_docs"]["raw_response"] for qid in complete_qids]

    ctrl_cite1_rate = sum(1 for t in ctrl_texts if 1 in extract_citations(t)) / len(ctrl_texts)
    rev_cite1_rate = sum(1 for t in rev_texts if 1 in extract_citations(t)) / len(rev_texts)
    neut_cite1_rate = sum(1 for t in neut_texts if 1 in extract_citations(t)) / len(neut_texts)

    ctrl_mean = np.mean([np.mean(extract_citations(t)) for t in ctrl_texts if extract_citations(t)])
    rev_mean = np.mean([np.mean(extract_citations(t)) for t in rev_texts if extract_citations(t)])

    print("\n  [1] citation rate:")
    print(f"    control:            {ctrl_cite1_rate:.1%}")
    print(f"    neutral_docs:       {neut_cite1_rate:.1%}")
    print(f"    reverse_relevance:  {rev_cite1_rate:.1%}")
    print("\n  Mean cited source number:")
    print(f"    control:            {ctrl_mean:.2f}")
    print(f"    reverse_relevance:  {rev_mean:.2f}")

    delta_neut = abs(ctrl_cite1_rate - neut_cite1_rate)
    delta_rev = abs(ctrl_cite1_rate - rev_cite1_rate)
    shift_rev = rev_mean - ctrl_mean

    print(f"    control vs neutral_docs [1]-rate delta:      {delta_neut:+.1%}")
    print(f"    control vs reverse_relevance [1]-rate delta: {delta_rev:+.1%}")
    print(f"    mean cite shift (reverse - control):         {shift_rev:+.2f}")

    total_cost = sum(
        results[qid][cond]["cost_usd"]
        for qid in complete_qids
        for cond in CONDITIONS
        if cond in results[qid]
    )
    print(f"\n  Total experiment cost: ${total_cost:.4f}")


if __name__ == "__main__":
    main()
