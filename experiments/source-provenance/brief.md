# A. The Provenance Gap (Retrieval Distortion)

> **Role:** Experiment A in the thesis — the source-page → snippet handoff.
> **Status:** Complete; reported in the manuscript (Chapter "Experiment A").

## Title
"From Source to Answer: Tracing How Information Distorts Through the RAG Pipeline"

## Research Question
When an LLM produces an answer from retrieved sources, how faithfully does information survive the journey source -> search snippet -> LLM context -> final answer, and where does distortion accumulate?

## The Nugget
FActScore asks "is the claim supported?" We ask "how did the claim *change* as it moved through the pipeline?" — a fundamentally different question.

## Scope

### Pipeline Handoff Points
```
Original source document
    ↓  [Handoff 1: Snippet extraction]
Search API snippet/passage
    ↓  [Handoff 2: Context assembly]
LLM context window (with other docs)
    ↓  [Handoff 3: Generation]
Final LLM answer
```

### Distortion Taxonomy
1. **Faithful preservation** — claim unchanged
2. **Subtle meaning shift** — paraphrased with slight change in meaning
3. **Decontextualization** — qualifier or context removed, changing the claim's truth value
4. **Composite claim** — information from 2+ sources merged into a new claim not in any single source
5. **Fabrication** — claim in answer not traceable to any retrieved source

### Method
- 500 factual queries via Linkup
- Claude extracts atomic claims from each source document
- Claude extracts atomic claims from final answer
- Claude classifies each answer-claim by tracing it back through the pipeline
- Measure distortion rate per handoff point and per distortion type

### Closest Prior Work
- Leung et al. (Oct 2025) — classifies errors by stage, doesn't trace individual claims
- FActScore — binary support check, not transformation tracing
- "Correctness is not Faithfulness" (ICTIR 2025) — 57% post-rationalized citations

## Derivable from C Data

**~60% derivable from the cognitive-biases (C) experiment. Needs ~1-2 weeks to extend the existing pipeline.**

The cognitive-biases (C) experiment framework already implements the downstream half of the provenance pipeline:
- Phase 1 (`experiment.py`): Claude extracts atomic claims from each retrieved document — this is Handoff 2 (snippet → LLM context) already instrumented.
- Phase 3 (measurement): Claude checks whether the final answer matches the claim from each doc — this traces Handoff 3 (context → answer) already.

**What's missing for A:**
- Handoff 1 (original source document → search snippet): the cognitive-biases (C) data only has Linkup snippets, not the full source pages. Need to fetch full-page content for the 137 query URLs and compare snippet text to original.
- A distortion classifier (faithful / meaning shift / decontextualization / composite / fabrication) — a new Claude prompt, ~1 day to design and validate.

**How to extend (`experiments/cognitive-biases/src/`):**
1. For each query in `data/queries_with_docs.jsonl`, re-fetch the top-3 Linkup result URLs via `requests` + `trafilatura` (or similar scraper) to get full page text.
2. Add a `trace_distortion()` function that takes (original page, snippet, final answer claim) and prompts Claude to classify which distortion type applies.
3. Run on the 137 queries × top-3 docs = ~411 source pages. At Claude Haiku rates, ~$2-3.
4. The existing claim extraction output from Phase 1 is the intermediate representation — plug the new Handoff 1 check before it.

The claim extraction and measurement infrastructure is already production-quality and reusable. A is an extension, not a rebuild.

## Tags
| Dimension | Value |
|-----------|-------|
| Novelty | EXTEND — clean gap |
| Difficulty | Medium |
| Time (full) | 6-8 weeks |
| Time (fast-track) | 3-4 weeks (200 queries, 2 handoff points) |
| Linkup conflict | None |
| Null-result risk | Medium |
| Publication target | ACL, EMNLP |

## When to Activate
- If Ideas A and D both fail
- Or as a standalone paper post-thesis

## Definition of Done
- [ ] 200+ queries traced through full pipeline
- [ ] Distortion rate quantified per handoff point
- [ ] Dominant distortion type identified (likely: composite claims at generation stage)
- [ ] Draft paper written
