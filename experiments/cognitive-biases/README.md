# A — Cognitive Biases in RAG Context Consumption

Code and data for the cognitive-biases sub-experiments of *Hidden Failure
Modes in AI-Native Search* (HEC Paris MSc thesis).

This module measures whether LLMs in a RAG pipeline exhibit anchoring (C1),
confirmation (C2), framing (C3), and availability (C4) biases when consuming
retrieved web documents. 27 models tested across 137 validated queries.

## Layout

```
experiments/cognitive-biases/
  pyproject.toml                 # uv project (Python 3.12+, ruff, mypy)
  design_decisions.md            # Non-obvious scope choices (C2 archive rationale, RAGAS scope)
  data/                          # queries_c1_core.jsonl, search_cache.jsonl
    _prep_cache/                 #   claim-extraction cache shared across all models (one file per bias)
  src/
    cli.py                       # `python -m src <subcommand>` entry point
    runner.py                    # multi-bias / multi-model experiment runner
    models.py                    # Pydantic data models: Query, Document, ExperimentCondition, LLMResponse
    llms.py                      # LLM dispatch: OpenAI, Anthropic, Ollama, OpenRouter, Modal vLLM
    pipeline.py                  # RAG pipeline: search_linkup, build_rag_prompt, call_llm_batch
    storage.py                   # File I/O: load_queries_jsonl, save/load results, checkpoints
    backends.py                  # registry of supported LLM providers
    bias_base.py                 # BiasExperiment ABC
    utils.py                     # paths, env loading, filename sanitization
    validate.py                  # query/cache validation
    studies/
      biases/                    # C1..C4 plug-ins (one file per bias)
        c1_anchoring.py
        c2_confirmation.py
        c3_framing.py
        c4_availability.py
        shared.py                # shared helpers (extract_answer_claim, etc.)
      extensions/
        mitigations.py           # debiasing prompt tests (shuffle, system prompt, source blinding)
        primacy_vs_trust.py      # tests whether position bias is architectural or search-trust based
    sweeps/
      sweep.py                   # multi-model sweep executor
      configs/
        closed_apis.yaml         # closed-source API models (GPT, Claude)
    analyses/                    # analysis and reporting modules
      bias_summary.py            # generic per-bias console summary (C1, C2, C4)
      framing.py                 # C3 framing: Wilcoxon + Cohen's d breakdowns
      cross_model.py             # cross-model heatmap and summary table
      generate_figures.py        # figure generation for thesis
      goodhart.py                # Goodhart RAGAS analysis
      mitigations.py             # mitigation comparison report
      primacy_vs_trust.py        # primacy-vs-trust framing report
    batch/                       # OpenAI Batch API tooling
      measure.py
      scheduler.py
    modal/                       # Modal vLLM deployment (see src/modal/README.md)
    _archive/                    # archived bias experiments (C2 authority)
  scripts/                       # one-off utilities
  notebooks/                     # reproduction + analysis notebooks
  results/                       # one subfolder per bias
    C1/  C2/  C3/  C4/
    GOODHART/  MIT/  PRIMACY_VS_TRUST/
    _archive/                    # archived C2 authority results
  logs/                          # run logs (gitignored)
```

## Quick start

```bash
cd experiments/cognitive-biases
uv sync

# Set API keys in .env at the repo root
cat > .env <<'EOF'
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
LINKUP_API_KEY=...
OPENROUTER_API_KEY=sk-or-...
EOF

# See available backends and subcommands
uv run python -m src list-backends
uv run python -m src --help
```

## Reproducing key results

### Single model, single bias

```bash
uv run python -m src run --bias C1 --mode pilot --model gpt-4o-mini
uv run python -m src run --bias C2 --mode full  --model claude-haiku-4-5-20251001
uv run python -m src run --bias C3 --mode full  --model local:qwen3:4b:think
```

`--mode pilot` runs a 20-query balanced subset. `--mode full` runs all 137
validated queries. Results land in `results/<BIAS>/` as
`<safe_model>_{responses,evaluated}.jsonl`.

Additional flags:
- `--skip-measure`: run Phase 1+2 (RAG inference) only, skip LLM measurement
- `--measure-only`: run Phase 3 (measurement) on existing response files
- `--retry-empty`: re-run conditions that produced empty responses

### Full sweeps (many models × all biases)

```bash
# Closed-source APIs (paid; ~$14 total for all 27 models × 4 biases)
uv run python -m src sweep --config src/sweeps/configs/closed_apis.yaml

# Local Ollama models (requires Ollama running on localhost:11434)
uv run python -m src run --bias C1,C2,C3,C4 --mode full --model local:qwen3:4b

# OpenRouter models (free tier; rate-limited — expect overnight)
uv run python -m src run --bias C1 --mode full --model or:qwen/qwen3-4b
```

### OpenAI Batch API for cheaper measurement

```bash
uv run python -m src batch submit       # submit all unmeasured rows
uv run python -m src batch check        # poll status; download when done
uv run python -m src batch parse        # write *_evaluated.jsonl
```

A small scheduler (`uv run python -m src.batch.scheduler`) re-checks every 3h.

### Self-hosted vLLM via Modal

```bash
# Deploy (uses the dispatcher)
scripts/run_modal.sh deploy qwen3-30b-a3b-think

# Point the experiment runner at the deployed endpoint
export MODAL_QWEN3_URL=https://<workspace>--qwen3-30b-a3b-think-vllm-serve.modal.run/v1
export MODAL_QWEN3_TAG_FILTER=qwen3:30b
export MODAL_QWEN3_MODEL=Qwen/Qwen3-30B-A3B-Thinking-2507
uv run python -m src run --bias C1 --model local:qwen3:30b-a3b:think --mode full
```

See `src/modal/README.md` for the full model registry and deployment notes.

### Analysis reports

```bash
uv run python -m src analyze c1 --model gpt-4o-mini      # C1 anchoring summary
uv run python -m src analyze c2 --model gpt-4o-mini      # C2 confirmation summary
uv run python -m src analyze c3                          # C3 framing: Wilcoxon + Cohen's d
uv run python -m src analyze c4 --model gpt-4o-mini      # C4 availability summary
uv run python -m src analyze primacy_vs_trust            # architectural-vs-trust framing test
uv run python -m src analyze mitigations                 # debiasing comparison
```

Thesis figures are generated from `src/analyses/generate_figures.py` and
saved to `results/`.

## Adding a new model

1. Pick the right backend (`uv run python -m src list-backends`).
2. For Ollama: tag must be pullable via `ollama pull`. Run directly with
   `python -m src run --model local:<tag> --bias C1`.
3. For OpenRouter: prefix with `or:` (e.g. `or:qwen/qwen3-4b`).
4. For Modal: deploy with `scripts/run_modal.sh deploy <name>`, set the
   `MODAL_QWEN3_URL` env var, then call as `local:<your-tag>`.

## Adding a new bias

1. Subclass `BiasExperiment` in `src/studies/biases/c5_<name>.py` (use
   `c1_anchoring.py` as a template).
2. Register it in `BIAS_REGISTRY` in `src/runner.py`.
3. Run the pilot: `uv run python -m src run --bias C5 --mode pilot --model gpt-4o-mini`.

## Code quality

```bash
uv run ruff check --fix src/
uv run ruff format src/
uv run mypy src/
```

## Cost notes

- Closed-API full sweep (4 biases × 137 queries × all commercial models): ~$14
  total; ~$7 with the OpenAI Batch API (50% discount).
- OpenRouter free tier: $0, but expect rate-limit retries; overnight runs.
- Local Ollama on M4 Max 36 GB: free; 30B-A3B models are slow — prefer Modal.
- Modal L40S: ~$4/h while warm; auto-scales to zero after `scaledown_minutes`
  (default 10 min).

## Linkup

The retrieval layer uses the Linkup search API. `search_linkup` is in
`src/pipeline.py`. Cached results shared across all experiments live in
`data/search_cache.jsonl`. Set `LINKUP_API_KEY` in `.env`.
