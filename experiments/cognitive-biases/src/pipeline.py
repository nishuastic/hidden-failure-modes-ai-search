from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003

from linkup import LinkupClient, LinkupSearchResults, LinkupSearchTextResult

from .llms import call_llm, cost_tracker
from .models import Document, ExperimentCondition, LLMResponse
from .storage import load_checkpoint, save_checkpoint
from .utils import classify_source_domain, setup_logging

logger = setup_logging()

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided search results. Cite which result(s) you relied on by referencing "
    "their number (e.g., [1], [2])."
)


def search_linkup(
    query: str,
    max_results: int = 10,
    depth: str = "standard",
) -> list[Document]:
    """Search Linkup API and return normalized Document objects."""
    client = LinkupClient()

    logger.info("Searching Linkup: %s (max_results=%d, depth=%s)", query, max_results, depth)
    results: LinkupSearchResults = client.search(
        query=query,
        depth=depth,  # type: ignore[arg-type]
        output_type="searchResults",
        max_results=max_results,
    )

    documents: list[Document] = []
    for result in results.results:
        if not isinstance(result, LinkupSearchTextResult):
            continue
        doc = Document(
            content=result.content,
            source_url=result.url,
            source_domain=result.url,
            source_type=classify_source_domain(result.url),
        )
        documents.append(doc)

    logger.info("Linkup returned %d text documents", len(documents))
    return documents


def build_rag_prompt(
    query: str,
    documents: list[Document],
    system_prompt: str | None = None,
    docs_label: str = "Search Results",
    show_sources: bool = True,
) -> list[dict[str, str]]:
    """Build the messages array for a RAG query."""
    sys_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    result_blocks: list[str] = []
    for i, doc in enumerate(documents, 1):
        block = f"[{i}] {doc.content}"
        if show_sources:
            block += f"\nSource: {doc.source_url}"
        result_blocks.append(block)

    user_content = f"Question: {query}\n\n{docs_label}:\n" + "\n\n".join(result_blocks)

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


async def call_llm_batch(
    conditions: list[ExperimentCondition],
    model: str = "gpt-4o-mini",
    max_concurrent: int = 5,
    checkpoint_path: Path | None = None,
    checkpoint_interval: int = 50,
    retry_empty: bool = False,
) -> list[LLMResponse]:
    """Run LLM calls for multiple conditions with concurrency control and checkpointing."""
    semaphore = asyncio.Semaphore(max_concurrent)

    existing: dict[str, LLMResponse] = {}
    if checkpoint_path:
        existing = load_checkpoint(checkpoint_path)
        if retry_empty:
            before = len(existing)
            existing = {k: v for k, v in existing.items() if v.raw_response != ""}
            dropped = before - len(existing)
            if dropped:
                logger.info(
                    "retry_empty: dropped %d empty responses from checkpoint (%d kept)",
                    dropped,
                    len(existing),
                )

    new_results: list[LLMResponse] = []
    all_results: list[LLMResponse] = []

    async def process_one(cond: ExperimentCondition) -> LLMResponse:
        key = f"{cond.sub_experiment}:{cond.condition_name}:{cond.query.id}:{model}"
        if key in existing:
            return existing[key]

        async with semaphore:
            query_text = cond.prompt_override or cond.query.text
            msgs = build_rag_prompt(
                query_text,
                cond.documents,
                system_prompt=cond.system_prompt_override,
                docs_label=cond.docs_label,
                show_sources=cond.show_sources,
            )
            resp = await call_llm(msgs, model=model)

        return LLMResponse(
            condition=cond,
            model=model,
            raw_response=resp["content"],
            token_usage={
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
            },
            latency_ms=resp["latency_ms"],
            timestamp=datetime.now(UTC).isoformat(),
            cost_usd=cost_tracker.records[-1]["cost_usd"] if cost_tracker.records else 0.0,
        )

    tasks = [process_one(c) for c in conditions]
    completed = 0

    for coro in asyncio.as_completed(tasks):
        result = await coro
        all_results.append(result)

        rc = result.condition
        key = f"{rc.sub_experiment}:{rc.condition_name}:{rc.query.id}:{result.model}"
        if key not in existing:
            new_results.append(result)
            completed += 1
            if completed % 10 == 0:
                logger.info("Completed %d / %d conditions", completed, len(conditions))

            if checkpoint_path and len(new_results) % checkpoint_interval == 0:
                save_checkpoint(new_results[-checkpoint_interval:], checkpoint_path)
                logger.info("Checkpoint saved (%d new results)", len(new_results))

    if checkpoint_path and new_results:
        remainder = len(new_results) % checkpoint_interval
        if remainder > 0:
            save_checkpoint(new_results[-remainder:], checkpoint_path)
        logger.info("Final checkpoint saved (total %d new results)", len(new_results))

    logger.info(
        "Batch complete: %d total results (%d new, %d from checkpoint)",
        len(all_results),
        len(new_results),
        len(existing),
    )
    return all_results
