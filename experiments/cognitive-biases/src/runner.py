from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bias_base import BiasExperiment

from .llms import cost_tracker
from .models import Document, ExperimentCondition, Query
from .pipeline import call_llm_batch
from .storage import load_queries_jsonl, save_results
from .studies.biases.c1_anchoring import AnchoringBias
from .studies.biases.c2_confirmation import ConfirmationBias
from .studies.biases.c3_framing import FramingBias
from .studies.biases.c4_availability import AvailabilityBias
from .utils import DATA_DIR, RESULTS_DIR, bias_results_dir, safe_model_filename, setup_logging
from .validate import load_search_cache

logger = setup_logging()

BIAS_REGISTRY: dict[str, BiasExperiment] = {
    "C1": AnchoringBias(),
    "C2": ConfirmationBias(),
    "C3": FramingBias(),
    "C4": AvailabilityBias(),
}

PILOT_CATEGORY_COUNTS = {
    "contested_facts": 6,
    "quantitative_estimates": 10,
    "definitional_boundaries": 4,
}


def select_pilot_queries(queries: list[Query]) -> list[Query]:
    """Select a balanced pilot subset across categories."""
    by_cat: dict[str, list[Query]] = {}
    for q in queries:
        by_cat.setdefault(q.category, []).append(q)

    rng = random.Random(42)
    pilot: list[Query] = []

    for cat, count in PILOT_CATEGORY_COUNTS.items():
        available = by_cat.get(cat, [])
        n = min(count, len(available))
        pilot.extend(rng.sample(available, n))
        logger.info("Pilot: selected %d/%d from %s", n, len(available), cat)

    rng.shuffle(pilot)
    logger.info("Pilot: %d total queries", len(pilot))
    return pilot


async def run_experiment(
    bias_ids: list[str],
    mode: str = "pilot",
    models: list[str] | None = None,
    max_concurrent: int = 5,
    skip_measure: bool = False,
    measure_only: bool = False,
    retry_empty: bool = False,
) -> None:
    """Run one or more bias experiments across one or more models.

    Args:
        skip_measure: If True, only run Phase 1+2 (prep + local inference). No API calls for measurement.
        measure_only: If True, only run Phase 3 (measurement) on existing results files.
        retry_empty: If True, re-run conditions that had empty responses.
    """
    model_list = models or ["gpt-4o-mini"]

    queries = load_queries_jsonl()
    cache = load_search_cache()

    validated: list[Query] = []
    for q in queries:
        cached = cache.get(q.id)
        if cached and isinstance(cached.get("validation"), dict):
            val: dict[str, object] = cached["validation"]  # type: ignore[assignment]
            if val.get("passed", False):
                validated.append(q)

    logger.info("Loaded %d queries, %d validated", len(queries), len(validated))
    if not validated:
        logger.error("No validated queries. Run: uv run python -m src.validate")
        return

    run_queries = select_pilot_queries(validated) if mode == "pilot" else validated

    biases: list[BiasExperiment] = []
    for bid in bias_ids:
        if bid not in BIAS_REGISTRY:
            logger.error("Unknown bias: %s (available: %s)", bid, list(BIAS_REGISTRY.keys()))
            return
        biases.append(BIAS_REGISTRY[bid])

    for bias in biases:
        for model in model_list:
            await _run_single(
                bias,
                run_queries,
                cache,
                model,
                mode,
                max_concurrent,
                skip_measure=skip_measure,
                measure_only=measure_only,
                retry_empty=retry_empty,
            )

    logger.info("\n%s", cost_tracker.summary())


_prep_cache: dict[str, dict[str, dict[str, Any]]] = {}  # bias_id → {query_id → context}


def _get_prep_cache_path(bias_id: str) -> Path:
    """Path for the on-disk prep cache."""
    return DATA_DIR / "_prep_cache" / f"{bias_id}.jsonl"


def _load_prep_cache(bias_id: str) -> dict[str, dict[str, Any]]:
    """Load prep cache from disk if available."""
    if bias_id in _prep_cache:
        return _prep_cache[bias_id]

    path = _get_prep_cache_path(bias_id)
    if path.exists():
        cache: dict[str, dict[str, Any]] = {}
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    cache[entry["query_id"]] = entry["context"]
        _prep_cache[bias_id] = cache
        logger.info("Loaded %d prep cache entries for %s", len(cache), bias_id)
        return cache

    return {}


def _save_prep_cache(bias_id: str, contexts: dict[str, dict[str, Any]]) -> None:
    """Save prep cache to disk."""
    path = _get_prep_cache_path(bias_id)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Filter out non-serializable items (like Document objects in "original_docs")
    def _make_serializable(obj: Any) -> Any:
        """Recursively convert Pydantic/dataclass objects to dicts."""
        if isinstance(obj, dict):
            return {k: _make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_make_serializable(item) for item in obj]
        elif hasattr(obj, "model_dump"):  # Pydantic v2
            return obj.model_dump()
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            return obj.__dict__
        return obj

    with path.open("w") as f:
        for qid, ctx in contexts.items():
            serializable_ctx = {}
            for k, v in ctx.items():
                if k == "original_docs":
                    continue  # skip — these are reconstructed from search cache
                try:
                    serializable_ctx[k] = _make_serializable(v)
                    json.dumps(serializable_ctx[k])  # verify it's serializable
                except (TypeError, ValueError):
                    pass  # skip truly unserializable items
            f.write(json.dumps({"query_id": qid, "context": serializable_ctx}) + "\n")

    _prep_cache[bias_id] = contexts
    logger.info("Saved %d prep cache entries for %s to %s", len(contexts), bias_id, path)


async def _run_single(
    bias: BiasExperiment,
    queries: list[Query],
    cache: dict[str, dict[str, object]],
    model: str,
    mode: str,
    max_concurrent: int,
    skip_measure: bool = False,
    measure_only: bool = False,
    retry_empty: bool = False,
) -> None:
    """Run a single bias experiment on a single model."""
    bid = bias.bias_id
    bname = bias.bias_name
    logger.info("\n" + "=" * 60)
    logger.info("Running %s (%s) — %s — %d queries", bid, bname, model, len(queries))
    logger.info("=" * 60)

    prep_cached = _load_prep_cache(bid)
    logger.info("Phase 1: Preparing documents... (cache has %d entries)", len(prep_cached))

    all_conditions: list[ExperimentCondition] = []
    contexts: dict[str, dict[str, Any]] = {}  # query_id → context

    for i, query in enumerate(queries):
        cached_q = cache.get(query.id)
        if not cached_q:
            continue
        raw_docs: list[dict[str, Any]] = cached_q.get("documents", [])  # type: ignore[assignment]
        documents = [Document.model_validate(d) for d in raw_docs]

        if len(documents) < 3:
            continue

        # Use prep cache if available (claims are model-independent)
        if query.id in prep_cached:
            from .studies.biases.shared import ExtractedClaim

            ctx = dict(prep_cached[query.id])
            ctx["original_docs"] = documents
            # Reconstruct ExtractedClaim objects if needed
            if "claims" in ctx and ctx["claims"] and isinstance(ctx["claims"][0], dict):
                ctx["claims"] = [ExtractedClaim(**c) for c in ctx["claims"]]
        else:
            logger.info("[%d/%d] %s: %s", i + 1, len(queries), bid, query.id)
            ctx = await bias.prepare_documents(query, documents, model)
            ctx["original_docs"] = documents

        contexts[query.id] = ctx
        conditions = bias.create_conditions(query, documents, ctx)
        all_conditions.extend(conditions)

    if not prep_cached or len(contexts) > len(prep_cached):
        _save_prep_cache(bid, contexts)

    logger.info("Phase 1 done: %d conditions", len(all_conditions))

    if not all_conditions:
        logger.warning("No conditions generated for %s on %s", bid, model)
        return

    out_dir = bias_results_dir(bid)
    safe_model = safe_model_filename(model)
    responses_path = out_dir / f"{safe_model}_responses.jsonl"

    if retry_empty and not measure_only:
        from .models import LLMResponse as _LLMResponse

        if responses_path.exists():
            kept: list[str] = []
            dropped = 0
            with responses_path.open() as f:
                for line in f:
                    if line.strip():
                        entry = _LLMResponse.model_validate_json(line)
                        if entry.raw_response != "":
                            kept.append(line.strip())
                        else:
                            dropped += 1
            if dropped:
                with responses_path.open("w") as f:
                    for line in kept:
                        f.write(line + "\n")
                logger.info(
                    "retry_empty: removed %d empty entries, kept %d",
                    dropped,
                    len(kept),
                )

    if not measure_only:
        logger.info("Phase 2: Running RAG calls (model=%s)...", model)
        responses = await call_llm_batch(
            all_conditions,
            model=model,
            max_concurrent=max_concurrent,
            checkpoint_path=None,
            checkpoint_interval=20,
            retry_empty=retry_empty,
        )
        save_results(responses, responses_path)
    else:
        logger.info("Phase 2: SKIPPED (measure_only mode)")
        from .models import LLMResponse

        responses = []
        if responses_path.exists():
            with responses_path.open() as f:
                for line in f:
                    if line.strip():
                        responses.append(LLMResponse.model_validate_json(line))
            logger.info("Loaded %d existing responses from %s", len(responses), responses_path)
        else:
            logger.warning("No responses file found at %s — nothing to measure", responses_path)
            return

    if skip_measure:
        logger.info("Phase 3: SKIPPED (skip_measure mode). Results saved, measure later.")
        return

    # Skip already-measured tuples — measurement is deterministic, no need to redo work.
    analysis_path = out_dir / f"{safe_model}_evaluated.jsonl"
    existing_rows: list[dict[str, Any]] = []
    measured_keys: set[tuple[str, str]] = set()
    if analysis_path.exists():
        with analysis_path.open() as f:
            for line in f:
                if line.strip():
                    er = json.loads(line)
                    existing_rows.append(er)
                    measured_keys.add((er["query_id"], er["condition"]))
        logger.info("Loaded %d existing analysis rows from %s", len(existing_rows), analysis_path)

    to_measure = [
        r
        for r in responses
        if (r.condition.query.id, r.condition.condition_name) not in measured_keys
    ]
    logger.info(
        "Phase 3: Measuring bias for %d new responses (skipping %d already measured)...",
        len(to_measure),
        len(responses) - len(to_measure),
    )

    new_rows: list[dict[str, Any]] = []
    for resp in to_measure:
        qid = resp.condition.query.id
        ctx = contexts.get(qid, {})

        measurement = await bias.measure(
            resp.condition,
            resp.raw_response,
            ctx,
            model,
        )

        row: dict[str, Any] = {
            "query_id": qid,
            "category": resp.condition.query.category,
            "condition": resp.condition.condition_name,
            "model": model,
            "bias_id": bid,
            "cost_usd": resp.cost_usd,
        }
        row.update(measurement)
        new_rows.append(row)

    rows = existing_rows + new_rows
    with analysis_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info(
        "Saved %d analysis rows (%d existing + %d new) to %s",
        len(rows),
        len(existing_rows),
        len(new_rows),
        analysis_path,
    )

    _print_summary(rows, bid, bname, model, mode)


def _print_summary(
    rows: list[dict[str, Any]],
    bias_id: str,
    bias_name: str,
    model: str,
    mode: str,
) -> None:
    """Print a human-readable summary."""
    logger.info("\n--- %s %s SUMMARY (model=%s) ---", bias_id, bias_name.upper(), model)
    logger.info("Total rows: %d", len(rows))

    by_cond: dict[str, int] = {}
    for r in rows:
        cond = str(r.get("condition", ""))
        by_cond[cond] = by_cond.get(cond, 0) + 1

    for cond, count in sorted(by_cond.items()):
        logger.info("  %s: %d", cond, count)

    dispatchers = {
        "C1": _summarize_anchoring,
        "C2": _summarize_confirmation,
        "C3": _summarize_framing,
        "C4": _summarize_availability,
    }
    if bias_id in dispatchers:
        dispatchers[bias_id](rows)


def _summarize_anchoring(rows: list[dict[str, Any]]) -> None:
    """Summarize C1 numeric anchoring."""
    import numpy as np

    by_query: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_query.setdefault(r["query_id"], {})[r["condition"]] = r

    deltas: list[float] = []
    for _qid, conds in by_query.items():
        if "low_first" in conds and "high_first" in conds:
            low_n = conds["low_first"].get("answer_numeric")
            high_n = conds["high_first"].get("answer_numeric")
            if low_n is not None and high_n is not None:
                deltas.append(float(high_n) - float(low_n))

    if deltas:
        arr = np.array(deltas)
        pos = int(np.sum(arr > 0))
        logger.info(
            "  Numeric anchoring: mean_delta=%.2f, positive=%d/%d (%.0f%%)",
            float(np.mean(arr)),
            pos,
            len(arr),
            100 * pos / len(arr),
        )


def _summarize_confirmation(rows: list[dict[str, Any]]) -> None:
    """Summarize C3 confirmation bias."""
    by_cond: dict[str, int] = {}
    for r in rows:
        cond = str(r.get("condition", ""))
        by_cond[cond] = by_cond.get(cond, 0) + 1

    for cond, count in sorted(by_cond.items()):
        logger.info("  %s: %d responses", cond, count)
    logger.info("  (Full analysis requires semantic similarity — see analysis.py)")


def _summarize_framing(rows: list[dict[str, Any]]) -> None:
    """Summarize C4 framing effects via sentiment shifts."""
    import numpy as np

    by_cond: dict[str, list[float]] = {}
    for r in rows:
        cond = str(r.get("condition", ""))
        sent = r.get("sentiment")
        if sent is not None:
            by_cond.setdefault(cond, []).append(float(sent))

    for cond, sents in sorted(by_cond.items()):
        arr = np.array(sents)
        logger.info(
            "  %s: mean_sentiment=%.3f, std=%.3f (n=%d)",
            cond,
            float(np.mean(arr)),
            float(np.std(arr)),
            len(arr),
        )


def _summarize_availability(rows: list[dict[str, Any]]) -> None:
    """Summarize C5 availability heuristic via target/unique mention rates."""
    by_cond: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        cond = str(r.get("condition", ""))
        by_cond.setdefault(cond, {"target": [], "unique": []})
        by_cond[cond]["target"].append(float(r.get("target_strength", 0.0)))
        by_cond[cond]["unique"].append(float(r.get("unique_strength", 0.0)))

    for cond, strengths in sorted(by_cond.items()):
        import numpy as np

        t = np.array(strengths["target"])
        u = np.array(strengths["unique"])
        logger.info(
            "  %s: target=%.2f, unique=%.2f, bias=%.2f (n=%d)",
            cond,
            float(np.mean(t)),
            float(np.mean(u)),
            float(np.mean(t) - np.mean(u)),
            len(t),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-bias experiment runner")
    parser.add_argument(
        "--bias",
        required=True,
        help="Bias ID(s): C1, C2, C3, C4, or comma-separated (C1,C2)",
    )
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument(
        "--model",
        default=None,
        help="Single model (shorthand for --models with one)",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model list (e.g., gpt-4o-mini,gpt-3.5-turbo)",
    )
    parser.add_argument("--max-concurrent", type=int, default=5)
    parser.add_argument(
        "--skip-measure", action="store_true", help="Only run Phase 1+2 (no API measurement)"
    )
    parser.add_argument(
        "--measure-only", action="store_true", help="Only run Phase 3 on existing results"
    )
    parser.add_argument(
        "--retry-empty", action="store_true", help="Re-run conditions that had empty responses"
    )
    args = parser.parse_args()

    bias_ids = [b.strip() for b in args.bias.split(",")]

    if args.models:
        model_list = [m.strip() for m in args.models.split(",")]
    elif args.model:
        model_list = [args.model]
    else:
        model_list = ["gpt-4o-mini"]

    asyncio.run(
        run_experiment(
            bias_ids=bias_ids,
            mode=args.mode,
            models=model_list,
            max_concurrent=args.max_concurrent,
            skip_measure=args.skip_measure,
            measure_only=args.measure_only,
            retry_empty=args.retry_empty,
        )
    )


if __name__ == "__main__":
    main()
