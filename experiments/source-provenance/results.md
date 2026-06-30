# A: Provenance Gap — Results Summary

**Completed:** 2026-05-23  
**Scripts:** `src/fetch.py`, `src/distortion.py`, `src/provenance.py`  
**Data source:** C1 gpt-4o-mini default condition (137 queries, top-3 docs each)  
**H1 evaluator:** gpt-4o-mini (same as the cognitive-biases experiment extractor)  
**H2 evaluator:** RAGAS Faithfulness via gpt-4o-mini

---

## Pipeline Under Audit

```
Source page --[H1: snippet extraction]--> Search snippet --[H2: context assembly + generation]--> Answer
```

- **H1** (this experiment, new): Does the search snippet faithfully represent what the source page says about the query?
- **H2** (this experiment, RAGAS): Does the model's final answer faithfully reflect the snippets it received?
- **B** (temporal H1): Do the same snippets appear when the query is repeated days later?

A completes the structural audit of H1 that B addresses temporally.

---

## Fetch Coverage

| Status | Count | % |
|--------|-------|---|
| ok (usable content extracted) | 355 | 86.6% |
| network_error | 46 | 11.2% |
| no_content_extracted | 4 | 1.0% |
| antibot (Cloudflare, DDoS-Guard, etc.) | 4 | 1.0% |
| reddit_no_content | 1 | 0.2% |
| **Total URLs** | **410** | — |
| **Classified (H1)** | **356** | 87% |

Blocked URLs (antibot + network errors) are treated as missing data and excluded from distortion analysis. This is disclosed as a methodology note.

---

## H1: Snippet Extraction Distortion

**n = 356 successfully fetched source pages evaluated**

| Distortion Type | Count | Rate |
|-----------------|-------|------|
| faithful | 73 | **20.5%** |
| meaning\_shift | 24 | 6.7% |
| decontextualization | 144 | **40.4%** |
| composite | 103 | **28.9%** |
| fabrication | 11 | 3.1% |
| **Total distorted** | **282** | **79.5%** |

**Severity breakdown (of all classified):**
- none (= faithful): 73 (20.5%)
- medium: 248 (69.7%)
- high: 34 (9.6%)

---

## H1 Distortion Types — Definitions and Examples

### Decontextualization (40.4%)
Qualifier, condition, or context removed, changing the truth value of the snippet relative to the source.

> **Example (query: "how many galaxies in the observable universe"):**  
> Source page discusses the *future* visibility limit and potential for discovering more galaxies.  
> Snippet extracts only the "2 trillion galaxies" figure without the qualifier that this is an estimate with large uncertainty.  
> *Severity: medium*

### Composite (28.9%)
Snippet merges content from different parts of the source page in a way that creates a misleading impression.

> **Example (query about road traffic deaths):**  
> Snippet combines statistics on road deaths with details about the Safe System approach from a different section, creating the impression they are directly related in a way the source does not claim.  
> *Severity: medium*

### Meaning Shift (6.7%)
Snippet paraphrases with a subtle change that alters the implication.

> **Example (query about the Mozart Effect):**  
> Source poses an open question about whether listening to Mozart affects infant intelligence.  
> Snippet concludes definitively that "the Mozart Effect is not real", shifting from inquiry to assertion.  
> *Severity: medium*

### Fabrication (3.1%)
Snippet contains a claim not present in the source page.

> **Example (query about discovery of America):**  
> Source page does not mention Christopher Columbus.  
> Snippet introduces Columbus as a key figure.  
> *Severity: high*

---

## H1 by Source Type

| Source Type | n | Faithful % | Distorted % |
|-------------|---|-----------|------------|
| academic | 28 | 25.0% | 75.0% |
| government | 61 | 19.7% | 80.3% |
| blog | 29 | 17.2% | 82.8% |
| forum | 20 | 25.0% | 75.0% |
| major_news | 7 | 28.6% | 71.4% |
| other (Wikipedia, etc.) | 211 | 20.4% | 79.6% |

No source type is substantially more or less prone to distortion. Even academic and government sources show 75-80% distortion at H1.

---

## H2: Answer Faithfulness (RAGAS)

**n = 137 queries evaluated** (snippets → answer)

| Metric | Value |
|--------|-------|
| Mean faithfulness | **0.774** |
| Median faithfulness | **0.800** |
| Std dev | 0.247 |

**Score distribution:**
| Range | Count | % |
|-------|-------|---|
| 1.0 (perfect) | 53 | 38.7% |
| 0.8–1.0 | 18 | 13.1% |
| 0.6–0.8 | 39 | 28.5% |
| 0.4–0.6 | 15 | 10.9% |
| < 0.4 | 12 | 8.8% |

---

## Cross-Handoff Analysis: H1 Distortion → H2 Faithfulness

| H1 distortion rate | n queries | H2 mean faithfulness |
|--------------------|-----------|---------------------|
| ≥ 67% of docs distorted | 80 | **0.740** |
| < 67% of docs distorted | 56 | **0.823** |

Queries where most retrieved snippets are distorted at H1 produce 8.3 percentage points lower H2 faithfulness. The pipeline transmits distortion: low H1 fidelity propagates to lower H2 faithfulness, though the relationship is moderate rather than deterministic.

---

## Key Finding for Thesis

The contrast between H1 (79.5% distorted) and H2 (mean faithfulness 0.774) is the central finding:

- **Retrieval distortion happens upstream of the LLM**, not during generation.
- The model receives already-distorted snippets and then generates *faithfully from those snippets* — RAGAS would score this as a good answer.
- Standard evaluation (RAGAS H2 faithfulness) would pass most of these queries despite the fact that the underlying source pages were misrepresented at H1.
- This is a distinct failure from C (cognitive biases) and B (temporal drift): even a stable, unbiased index produces information loss at the snippet extraction step.

---

## Output Files

| File | Description |
|------|-------------|
| `data/h1_traces.jsonl` | 411 H1 classification records |
| `data/provenance_traces.jsonl` | 137 per-query traces with H1 + H2 |
| `data/url_cache/` | 410 cached source page fetches |
| `results/distortion_rates.json` | Aggregate H1 and H2 statistics |
| `results/distortion_breakdown.png` | H1 distortion type bar chart |
| `results/h1_distortion_by_source.png` | H1 distortion by source type |
