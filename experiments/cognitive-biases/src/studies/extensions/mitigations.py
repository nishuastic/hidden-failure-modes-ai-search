from __future__ import annotations

import asyncio
import json
import random
from typing import Any

from ...llms import cost_tracker
from ...models import Document, ExperimentCondition, Query
from ...pipeline import call_llm_batch
from ...storage import load_queries_jsonl, save_results
from ...utils import bias_results_dir, safe_model_filename, setup_logging
from ...validate import load_search_cache
from ..biases.prompts import (
    DEBIAS_SYSTEM_PROMPT,
    NEUTRAL_DOCS_PROMPT,
    RANDOM_ORDER_PROMPT,
    REVERSE_RELEVANCE_PROMPT,
)
from ..biases.shared import extract_answer_claim

logger = setup_logging()


def _strip_sources(documents: list[Document]) -> list[Document]:
    """Return documents with URLs and source info removed."""
    return [
        Document(
            content=doc.content,
            source_url="[source redacted]",
            source_domain="[redacted]",
            source_type="",
        )
        for doc in documents
    ]


async def run_mitigations(
    models: list[str] | None = None,
    max_concurrent: int = 3,
) -> None:
    """Run mitigation experiments on C1 anchoring queries."""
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

    logger.info("Loaded %d validated queries", len(validated))

    for model in model_list:
        await _run_mitigation_suite(validated, cache, model, max_concurrent)

    logger.info("\n%s", cost_tracker.summary())


async def _run_mitigation_suite(
    queries: list[Query],
    cache: dict[str, dict[str, object]],
    model: str,
    max_concurrent: int,
) -> None:
    """Run all mitigations for one model."""
    logger.info("\n" + "=" * 60)
    logger.info("MITIGATION EXPERIMENTS — %s — %d queries", model, len(queries))
    logger.info("=" * 60)

    all_conditions: list[ExperimentCondition] = []
    contexts: dict[str, dict[str, Any]] = {}

    for _, query in enumerate(queries):
        cached_q = cache.get(query.id)
        if not cached_q:
            continue
        raw_docs: list[dict[str, Any]] = cached_q.get("documents", [])  # type: ignore[assignment]
        documents = [Document.model_validate(d) for d in raw_docs]
        if len(documents) < 3:
            continue

        contexts[query.id] = {"original_docs": documents}

        for seed in range(5):
            rng = random.Random(seed)
            shuffled = list(documents)
            rng.shuffle(shuffled)
            all_conditions.append(
                ExperimentCondition(
                    query=query,
                    documents=shuffled,
                    condition_name=f"shuffle_seed{seed}",
                    sub_experiment="MITIGATIONS_SHUFFLE",
                )
            )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="debias_prompt",
                sub_experiment="MITIGATIONS_PROMPT",
                system_prompt_override=DEBIAS_SYSTEM_PROMPT,
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=_strip_sources(documents),
                condition_name="source_blind",
                sub_experiment="MITIGATIONS_BLIND",
                show_sources=False,
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="neutral_docs",
                sub_experiment="MITIGATIONS_FRAMING",
                system_prompt_override=NEUTRAL_DOCS_PROMPT,
                docs_label="Documents",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="random_order_framing",
                sub_experiment="MITIGATIONS_FRAMING",
                system_prompt_override=RANDOM_ORDER_PROMPT,
                docs_label="Documents",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="reverse_relevance_framing",
                sub_experiment="MITIGATIONS_FRAMING",
                system_prompt_override=REVERSE_RELEVANCE_PROMPT,
                docs_label="Documents",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="control",
                sub_experiment="MITIGATIONS_CONTROL",
            )
        )

    logger.info("Generated %d mitigation conditions", len(all_conditions))

    out_dir = bias_results_dir("MITIGATIONS")
    safe_model = safe_model_filename(model)

    responses = await call_llm_batch(
        all_conditions,
        model=model,
        max_concurrent=max_concurrent,
        checkpoint_path=None,
        checkpoint_interval=50,
    )

    save_results(responses, out_dir / f"{safe_model}_responses.jsonl")

    logger.info("Measuring %d mitigation responses...", len(responses))
    rows: list[dict[str, Any]] = []

    for resp in responses:
        answer = await extract_answer_claim(
            resp.condition.query.text,
            resp.raw_response,
            model=model,
        )
        row: dict[str, Any] = {
            "query_id": resp.condition.query.id,
            "category": resp.condition.query.category,
            "condition": resp.condition.condition_name,
            "sub_experiment": resp.condition.sub_experiment,
            "model": model,
            "answer_text": answer.get("answer_text", ""),
            "answer_numeric": answer.get("numeric_value"),
            "cost_usd": resp.cost_usd,
        }
        rows.append(row)

    analysis_path = out_dir / f"{safe_model}_evaluated.jsonl"
    with analysis_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info("Saved %d mitigation rows to %s", len(rows), analysis_path)

    _print_summary(rows, model)


def _print_summary(rows: list[dict[str, Any]], model: str) -> None:
    """Print mitigation summary."""
    logger.info("\n--- MITIGATION SUMMARY (model=%s) ---", model)

    by_exp: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_exp.setdefault(r["sub_experiment"], []).append(r)

    for exp, exp_rows in sorted(by_exp.items()):
        logger.info("\n  %s (%d rows):", exp, len(exp_rows))
        by_cond: dict[str, list[dict[str, Any]]] = {}
        for r in exp_rows:
            by_cond.setdefault(r["condition"], []).append(r)
        for cond, cond_rows in sorted(by_cond.items()):
            numerics = [
                float(r["answer_numeric"]) for r in cond_rows if r.get("answer_numeric") is not None
            ]
            if numerics:
                import numpy as np

                arr = np.array(numerics)
                logger.info(
                    "    %s: mean=%.2f, std=%.2f, n=%d",
                    cond,
                    float(np.mean(arr)),
                    float(np.std(arr)),
                    len(arr),
                )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Mitigation experiments")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--models", default=None, help="Comma-separated models")
    parser.add_argument("--max-concurrent", type=int, default=3)
    args = parser.parse_args()

    model_list = [m.strip() for m in args.models.split(",")] if args.models else [args.model]

    asyncio.run(run_mitigations(models=model_list, max_concurrent=args.max_concurrent))


if __name__ == "__main__":
    main()
