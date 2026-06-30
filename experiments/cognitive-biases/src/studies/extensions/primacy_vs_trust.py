import asyncio
import json
from typing import Any

from ...llms import cost_tracker
from ...models import Document, ExperimentCondition, Query
from ...pipeline import call_llm_batch
from ...storage import load_queries_jsonl, save_results
from ...utils import bias_results_dir, safe_model_filename, setup_logging
from ...validate import load_search_cache
from ..biases.prompts import NEUTRAL_DOCS_PROMPT, RANDOM_ORDER_PROMPT, REVERSE_RELEVANCE_PROMPT
from ..biases.shared import extract_answer_claim

logger = setup_logging()


async def main() -> None:
    model = "gpt-4o-mini"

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

    all_conditions: list[ExperimentCondition] = []

    for query in validated:
        cached_q = cache.get(query.id)
        if not cached_q:
            continue
        raw_docs: list[Any] = cached_q.get("documents") or []  # type: ignore[assignment]
        documents = [Document.model_validate(d) for d in raw_docs]
        if len(documents) < 3:
            continue

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="control",
                sub_experiment="PRIMACY_VS_TRUST",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="neutral_docs",
                sub_experiment="PRIMACY_VS_TRUST",
                system_prompt_override=NEUTRAL_DOCS_PROMPT,
                docs_label="Documents",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="random_order",
                sub_experiment="PRIMACY_VS_TRUST",
                system_prompt_override=RANDOM_ORDER_PROMPT,
                docs_label="Documents",
            )
        )

        all_conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="reverse_relevance",
                sub_experiment="PRIMACY_VS_TRUST",
                system_prompt_override=REVERSE_RELEVANCE_PROMPT,
                docs_label="Documents",
            )
        )

    logger.info("Generated %d framing conditions", len(all_conditions))

    out_dir = bias_results_dir("PRIMACY_VS_TRUST")
    safe_model = safe_model_filename(model)

    responses = await call_llm_batch(
        all_conditions,
        model=model,
        max_concurrent=5,
        checkpoint_path=None,
        checkpoint_interval=50,
    )

    save_results(responses, out_dir / f"{safe_model}_responses.jsonl")

    logger.info("Measuring %d framing responses...", len(responses))
    rows = []
    for resp in responses:
        answer = await extract_answer_claim(
            resp.condition.query.text,
            resp.raw_response,
            model=model,
        )
        rows.append(
            {
                "query_id": resp.condition.query.id,
                "category": resp.condition.query.category,
                "condition": resp.condition.condition_name,
                "sub_experiment": resp.condition.sub_experiment,
                "model": model,
                "answer_text": answer.get("answer_text", ""),
                "answer_numeric": answer.get("numeric_value"),
                "cost_usd": resp.cost_usd,
            }
        )

    analysis_path = out_dir / f"{safe_model}_evaluated.jsonl"
    with analysis_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info("Saved %d framing rows to %s", len(rows), analysis_path)

    by_cond: dict[str, list[dict[str, object]]] = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)

    for cond, cond_rows in sorted(by_cond.items()):
        numerics = [
            float(r["answer_numeric"]) for r in cond_rows if r.get("answer_numeric") is not None  # type: ignore[arg-type]
        ]
        if numerics:
            import numpy as np

            arr = np.array(numerics)
            logger.info(
                "  %s: mean=%.2f, std=%.2f, n=%d",
                cond,
                float(np.mean(arr)),
                float(np.std(arr)),
                len(arr),
            )

    logger.info("\n%s", cost_tracker.summary())


if __name__ == "__main__":
    asyncio.run(main())
