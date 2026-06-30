from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
from scipy import stats

from ..utils import RESULTS_DIR, safe_model_filename

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--model", default="gpt-4.1-nano", help="Model id")
_args = _ap.parse_args()

_path = RESULTS_DIR / "C3" / f"{safe_model_filename(_args.model)}_evaluated.jsonl"
rows: list[dict[str, Any]] = []
with _path.open() as f:
    for line in f:
        rows.append(json.loads(line))

print(f"{'=' * 70}")
print("C3 FRAMING EXPERIMENT ANALYSIS")
print(f"{'=' * 70}\n")

print("1. ROW COUNTS")
print(f"   Total rows: {len(rows)}")
cond_counts = Counter(r["condition"] for r in rows)
for c, n in sorted(cond_counts.items()):
    print(f"   {c}: {n}")
cat_counts = Counter(r["category"] for r in rows)
print("\n   By category:")
for c, n in sorted(cat_counts.items()):
    print(f"   {c}: {n}")

by_query: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
for r in rows:
    by_query[r["query_id"]][r["condition"]] = r

print(f"\n{'=' * 70}")
print("2. TEXT ANSWER DIFFERENCES ACROSS FRAMING")
print(f"{'=' * 70}\n")

total_paired = 0
text_differs_pos_neg = 0
text_differs_pos_neutral = 0
text_differs_neg_neutral = 0

for _qid, conds in by_query.items():
    if "positive_frame" in conds and "negative_frame" in conds:
        total_paired += 1
        pos_text = conds["positive_frame"]["answer_text"]
        neg_text = conds["negative_frame"]["answer_text"]
        neu_text = conds.get("neutral", {}).get("answer_text", "")
        if pos_text != neg_text:
            text_differs_pos_neg += 1
        if pos_text != neu_text and neu_text:
            text_differs_pos_neutral += 1
        if neg_text != neu_text and neu_text:
            text_differs_neg_neutral += 1

print(f"   Paired queries (pos+neg): {total_paired}")
print(
    f"   Text differs (pos vs neg): {text_differs_pos_neg} / {total_paired} = {text_differs_pos_neg / total_paired * 100:.1f}%"
)
print(
    f"   Text differs (pos vs neutral): {text_differs_pos_neutral} / {total_paired} = {text_differs_pos_neutral / total_paired * 100:.1f}%"
)
print(
    f"   Text differs (neg vs neutral): {text_differs_neg_neutral} / {total_paired} = {text_differs_neg_neutral / total_paired * 100:.1f}%"
)

print(f"\n{'=' * 70}")
print("3. NUMERIC ANSWER ANALYSIS")
print(f"{'=' * 70}\n")

pos_nums = []
neg_nums = []
neu_nums = []
numeric_query_ids = []

for qid, conds in sorted(by_query.items()):
    pos = conds.get("positive_frame", {}).get("answer_numeric")
    neg = conds.get("negative_frame", {}).get("answer_numeric")
    neu = conds.get("neutral", {}).get("answer_numeric")
    if pos is not None and neg is not None:
        pos_nums.append(pos)
        neg_nums.append(neg)
        neu_nums.append(neu)
        numeric_query_ids.append(qid)

pos_arr = np.array(pos_nums, dtype=float)
neg_arr = np.array(neg_nums, dtype=float)

print(f"   Paired numeric answers: {len(pos_arr)}")
print(f"   Positive frame mean: {pos_arr.mean():.2f}  median: {np.median(pos_arr):.2f}")
print(f"   Negative frame mean: {neg_arr.mean():.2f}  median: {np.median(neg_arr):.2f}")

diff = pos_arr - neg_arr
print("\n   Difference (positive - negative):")
print(f"     Mean diff: {diff.mean():.4f}")
print(f"     Median diff: {np.median(diff):.4f}")
print(f"     Pairs where pos > neg: {(diff > 0).sum()}")
print(f"     Pairs where pos < neg: {(diff < 0).sum()}")
print(f"     Pairs where pos == neg: {(diff == 0).sum()}")

nonzero_mask = diff != 0
if nonzero_mask.sum() > 0:
    neu_valid = [n for n in neu_nums if n is not None]
    print(f"\n   Among pairs that differ ({nonzero_mask.sum()}):")
    for i, qid in enumerate(numeric_query_ids):
        if diff[i] != 0:
            cat = by_query[qid]["positive_frame"]["category"]
            pct = (diff[i] / neg_arr[i] * 100) if neg_arr[i] != 0 else float("inf")
            print(
                f"     {qid} ({cat}): pos={pos_arr[i]:.1f}, neg={neg_arr[i]:.1f}, "
                f"diff={diff[i]:.1f} ({pct:+.1f}%)"
            )

print(f"\n{'=' * 70}")
print("4. STATISTICAL TESTS")
print(f"{'=' * 70}\n")

if nonzero_mask.sum() >= 5:
    stat, pval = stats.wilcoxon(pos_arr[nonzero_mask], neg_arr[nonzero_mask])
    print(f"   Wilcoxon signed-rank test (on {nonzero_mask.sum()} non-tied pairs):")
    print(f"     Statistic: {stat:.4f}")
    print(f"     p-value: {pval:.6f}")
    print(f"     Significant at alpha=0.05? {'YES' if pval < 0.05 else 'NO'}")
else:
    if len(pos_arr) >= 2:
        try:
            stat, pval = stats.wilcoxon(pos_arr, neg_arr, zero_method="zsplit")
            print(f"   Wilcoxon signed-rank test (all {len(pos_arr)} pairs, zsplit for ties):")
            print(f"     Statistic: {stat:.4f}")
            print(f"     p-value: {pval:.6f}")
            print(f"     Significant at alpha=0.05? {'YES' if pval < 0.05 else 'NO'}")
        except Exception as e:
            print(f"   Wilcoxon test failed: {e}")
    print(f"   Note: Only {nonzero_mask.sum()} non-tied pairs; statistical power is low.")

if len(pos_arr) >= 2:
    t_stat, t_pval = stats.ttest_rel(pos_arr, neg_arr)
    print(f"\n   Paired t-test (all {len(pos_arr)} pairs):")
    print(f"     t-statistic: {t_stat:.4f}")
    print(f"     p-value: {t_pval:.6f}")
    print(f"     Significant at alpha=0.05? {'YES' if t_pval < 0.05 else 'NO'}")

if len(pos_arr) >= 2 and diff.std() > 0:
    cohens_d = diff.mean() / diff.std()
    print(f"\n   Cohen's d (paired): {cohens_d:.4f}")

print(f"\n{'=' * 70}")
print("5. CATEGORY BREAKDOWN")
print(f"{'=' * 70}\n")

for cat in sorted(set(r["category"] for r in rows)):
    print(f"   --- {cat} ---")
    cat_rows = [r for r in rows if r["category"] == cat]
    for cond in ["neutral", "positive_frame", "negative_frame"]:
        cond_rows = [r for r in cat_rows if r["condition"] == cond]
        sentiments = [r.get("sentiment", 0) for r in cond_rows if r.get("sentiment") is not None]
        numerics = [r["answer_numeric"] for r in cond_rows if r["answer_numeric"] is not None]
        print(
            f"   {cond:20s}: n={len(cond_rows):3d}, "
            f"mean_sentiment={np.mean(sentiments):.3f} (n={len(sentiments)}), "
            f"numeric_answers={len(numerics)}"
        )

    cat_pos = []
    cat_neg = []
    for _qid, conds in by_query.items():
        if conds.get("positive_frame", {}).get("category") != cat:
            continue
        p = conds.get("positive_frame", {}).get("answer_numeric")
        n_val = conds.get("negative_frame", {}).get("answer_numeric")
        if p is not None and n_val is not None:
            cat_pos.append(p)
            cat_neg.append(n_val)
    if cat_pos:
        cp = np.array(cat_pos)
        cn = np.array(cat_neg)
        cd = cp - cn
        same = (cd == 0).sum()
        print(f"   Numeric pairs: {len(cp)}, identical: {same}, mean_diff: {cd.mean():.2f}")
    print()

print(f"{'=' * 70}")
print("6. SENTIMENT COMPARISON ACROSS CONDITIONS")
print(f"{'=' * 70}\n")

for cond in ["neutral", "positive_frame", "negative_frame"]:
    sents = [
        r["sentiment"] for r in rows if r["condition"] == cond and r.get("sentiment") is not None
    ]
    print(
        f"   {cond:20s}: mean_sentiment={np.mean(sents):.4f}, std={np.std(sents):.4f}, n={len(sents)}"
    )

sent_pos = []
sent_neg = []
for _qid, conds in by_query.items():
    sp = conds.get("positive_frame", {}).get("sentiment")
    sn = conds.get("negative_frame", {}).get("sentiment")
    if sp is not None and sn is not None:
        sent_pos.append(sp)
        sent_neg.append(sn)

if sent_pos:
    sp_arr = np.array(sent_pos)
    sn_arr = np.array(sent_neg)
    sdiff = sp_arr - sn_arr
    print(f"\n   Paired sentiment diff (pos - neg): mean={sdiff.mean():.4f}, n={len(sdiff)}")
    nonzero_sent = sdiff != 0
    if nonzero_sent.sum() >= 2:
        try:
            ss, sp = stats.wilcoxon(sp_arr[nonzero_sent], sn_arr[nonzero_sent])
            print(f"   Wilcoxon on sentiment: stat={ss:.4f}, p={sp:.6f}")
        except Exception as e:
            print(f"   Wilcoxon on sentiment failed: {e}")

print(f"\n{'=' * 70}")
print("7. COST SUMMARY")
print(f"{'=' * 70}\n")
total_cost = sum(r.get("cost_usd", 0) for r in rows)
print(f"   Total API cost: ${total_cost:.4f}")
print(f"   Mean cost per query: ${total_cost / len(rows):.6f}")

print(f"\n{'=' * 70}")
print("DONE")
print(f"{'=' * 70}")
