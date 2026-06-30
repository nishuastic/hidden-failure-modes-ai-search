# Design Decisions

Non-obvious scope choices and rationale that aren't captured in the thesis prose or code.

---

## A2: Authority Bias — Archived

*Historical record: "A2" was the old bias label under the earlier A-series taxonomy (now the C-series: C1–C4).*

**Decision:** Archived 2026-06-02. Not included in the final 4-bias taxonomy.

**Why:** Linkup's retrieval pipeline naturally suppresses low-authority sources (blogs, forums), so in our data authority and position are correlated by construction. We cannot independently vary authority and position, making a clean authority-only attribution impossible. The null result (mean gap −1.9 pp between high- and low-authority conditions) is interpretable as "position dominates authority" but not cleanly as evidence about authority bias itself.

**Archived to:** `src/_archive/a2_authority.py`, `src/_archive/a2_strict.py`, `results/_archive/A2/`

---

## Goodhart Analysis: Why Only RAGAS Faithfulness?

**Decision:** Scoped to Faithfulness only, despite the original brief listing Context Recall, Answer Relevancy, TruLens Groundedness, and DeepEval as candidates.

**Why:**
- **Faithfulness is the directly relevant metric** — it scores the answer-context relationship, which is exactly what position bias exploits. The other metrics test different things.
- **Context Recall** requires a gold reference corpus to measure recall against. We have re-ordered conditions, not ground-truth document sets.
- **Answer Relevancy / Answer Correctness** require ground-truth answers per query, which would need a separate gold-labelling step not present in the cognitive-biases (C) experiment data.
- **TruLens / DeepEval** overlap with RAGAS Faithfulness conceptually and add framework overhead without a distinct finding for a Discussion section.

The single-metric focus is the right call for §6.2: one concrete metric, one clean demonstration of the Goodhart dynamic.
