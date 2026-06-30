# B. SearchDrift: Temporal Stability of AI Search APIs

> **Role:** Experiment B in the thesis — the retrieval → context handoff.
> **Status:** Complete; reported in the manuscript (Chapter "Experiment B").

## Title
"The Same Query, Different Day, Different Answer: Measuring Temporal Instability in AI Search APIs"

## Research Question
How stable are results returned by AI search APIs over time for the same queries, and does this instability create reproducibility problems for downstream AI applications?

## The Nugget
Nobody has ever measured the fine-grained temporal stability of AI search APIs. We do it for the first time and find that even settled facts get different search results day to day.

## Scope

### Query Dataset: 100 Queries Across 4 Categories

| Category | Count | Source | Purpose |
|----------|-------|--------|---------|
| Stable + Easy (control) | 30 | Manual originals | Baseline noise measurement with single-answer controls |
| Stable + Confusing (novel) | 40 | FreshQA | Settled false-premise items with noisy web evidence |
| Evolving (expected drift) | 15 | FreshQA | Legitimate world-change baseline with explicit cadence metadata |
| Ambiguous | 15 | AmbigQA | Underspecified-query baseline with multiple valid interpretations |

The curated dataset now lives in `research/C-searchdrift/data/queries.jsonl` and every row carries:
- category metadata
- benchmark provenance (`source_dataset`, `source_example_id`, `source_paper_url`)
- answer regime (`single_stable`, `false_premise`, `time_sensitive`, `ambiguous`)
- expected drift driver (`index_noise`, `world_change`, `ambiguity`)
- cadence labels for evolving queries
- inclusion rationale for auditability

### Data Collection Plan: $0 Budget

**All APIs — Every 3 days (100 queries x ~10/month = ~1,000/month — fits free tiers):**
| API | Queries/cycle | Monthly | Cost |
|-----|--------------|---------|------|
| Linkup | 100 | ~1,000 | $0 (employer) |
| Serper | 100 | ~1,000 | $0 (free tier) |
| Exa | 100 | ~1,000 | $0 (free tier) |
| Tavily | 100 | ~1,000 | $0 (free tier) |
| Parallel | 100 | ~1,000 | Check free tier (parallel.ai) |

**Duration:** 2-3 months (60-90 days)
**Total cost:** $0-50/month

### Storage
- `queries.jsonl` for the curated benchmark-backed query set
- SQLite for collection runs and result snapshots
- Query metadata persisted in a dedicated `queries` table for reproducibility
- Each result record: `{timestamp, api, query_id, query_text, query_category, results: [{url, title, snippet, rank}]}`
- ~100 queries x 5 APIs x ~10 results = ~5,000 records/cycle (every 3 days) = ~150K records over 90 days (tiny)

### Analysis Plan (Week 8-12)
1. **Retrieval-level drift:** Jaccard similarity of result URL sets, day-over-day and week-over-week
2. **Rank-level drift:** Kendall tau of ranking orders
3. **Answer-level drift (LLM judge):** Feed each day's top-3 snippets into a fixed RAG prompt, run a binary judge (Haiku, temp=0) to compare answers: "Same core factual claim? Yes / No / Partially." Validate judge on ~20 hand-labeled examples. Connects retrieval drift to actual downstream failure — the core thesis claim.
4. **Category comparison:** "Stable + Confusing" vs. "Stable + Easy" — do confusing queries drift more?
5. **Cross-API comparison:** Which APIs are most/least stable? (Exa, Linkup, Serper, Tavily — Parallel flagged as partial)
6. **Drift detection metric:** Define a threshold for "material change" in results

**Data cutoff:** ~June 10 (~60 days / ~20 cycles). Analysis starts after cutoff.

## Key Prior Work to Cite
| Paper | What It Did | What It Didn't Do |
|-------|------------|------------------|
| FreshQA (ACL Findings 2024) | Temporal query classification | Not longitudinal measurement |
| AmbigQA (EMNLP 2020) | Ambiguous open-domain QA | Not temporal API consistency measurement |
| ReproRAG (Sep 2025) | Vector DB reproducibility | NOT external API temporal drift |
| "Still Fresh?" (March 2026) | Corpus drift at yearly intervals | NOT daily API-level |
| Linkup blog | Acknowledges "batch inconsistency" | Never quantifies it |

## Tags
| Dimension | Value |
|-----------|-------|
| Novelty | NOVEL |
| Difficulty | Low (setup) + patience |
| Time (full) | 12 weeks data + 2 weeks analysis |
| Time (fast-track) | 5 weeks data + 1 week analysis |
| Hands-on effort | ~3 days total |
| Linkup conflict | Low risk |
| Null-result risk | Medium — hedge with "stable+confusing" category |
| Publication target | SIGIR/ECIR industry track |
| Cost | $0-50/month |

## Risks & Mitigations
| Risk | Mitigation |
|------|-----------|
| APIs are very stable → boring result | "Stable+confusing" vs "stable+easy" comparison is the hedge |
| Free tier limits hit | Drop to 3 APIs (Linkup + 2 competitors) |
| Linkup looks bad in comparison | Discuss with Denis. Option: anonymize as "API A, B, C, D, E" |
| Cron job breaks | Simple monitoring — check daily that data is accumulating |

## Known Data Issues

### Parallel AI degradation (from May 7 onwards)
From May 7, Parallel started returning fewer results per query and failing to complete all 100 queries per cycle — silently (HTTP 200, thin payload, no error logged to DB):

| Date | Queries completed | Total results | Avg results/query |
|------|------------------|---------------|-------------------|
| Apr 16–May 4 | 100/100 | 1000 | 10.0 ✓ |
| May 7 | 95/100 | 840 | 8.8 |
| May 10 | 90/100 | 325 | 3.6 |
| May 13 | 96/100 | 474 | 4.9 |
| May 16 | 92/100 | 591 | 6.4 |

**Resolution:** Parallel is clean for cycles Apr 16–May 4 (4 full cycles). From May 7 onward, treat its data as partial/degraded. In analysis, flag Parallel separately and focus cross-API comparison on the 4 reliable APIs (Exa, Linkup, Serper, Tavily). No code fix needed — the data is what it is.

## Definition of Done
- [x] Cron jobs running for all 5 APIs
- [x] 100 queries curated in `queries.jsonl` with provenance and drift metadata
- [ ] 60+ days of data collected (currently 36 days / 13 cycles as of May 18 — target June 10)
- [ ] Analysis complete: Jaccard, Kendall tau, answer stability (LLM judge) per category per API
- [ ] Drift detection metric defined
- [ ] Draft paper / thesis chapter written
