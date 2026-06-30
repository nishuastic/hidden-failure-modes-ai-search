#!/usr/bin/env python3
"""Build prep caches for C1, C2, C3, C4 so local model runs skip Phase 1.

Saves incrementally — safe to restart on crash. Skips already-cached queries.
"""

import asyncio
import json
from pathlib import Path

from src.models import Document, Query
from src.runner import BIAS_REGISTRY
from src.storage import load_queries_jsonl
from src.utils import DATA_DIR, setup_logging
from src.validate import load_search_cache

logger = setup_logging()

CACHE_DIR = DATA_DIR


def _cache_path(bias_id: str) -> Path:
    return CACHE_DIR / "_prep_cache" / f"{bias_id}.jsonl"


def _load_existing(bias_id: str) -> dict[str, dict]:
    """Load already-cached queries."""
    path = _cache_path(bias_id)
    cache: dict[str, dict] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    cache[entry["query_id"]] = entry["context"]
    return cache


def _make_serializable(obj: object) -> object:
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


def _append_one(bias_id: str, query_id: str, ctx: dict) -> None:
    """Append one query's prep to the cache file."""
    path = _cache_path(bias_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for k, v in ctx.items():
        if k == "original_docs":
            continue
        try:
            converted = _make_serializable(v)
            json.dumps(converted)  # verify
            serializable[k] = converted
        except (TypeError, ValueError):
            pass
    with path.open("a") as f:
        f.write(json.dumps({"query_id": query_id, "context": serializable}) + "\n")


async def build_one_bias(bias_id: str, validated: list[Query], search_cache: dict) -> None:
    """Build prep cache for one bias, resuming from existing cache."""
    bias = BIAS_REGISTRY[bias_id]
    existing = _load_existing(bias_id)
    logger.info(
        "\n=== %s: %d cached, %d remaining ===",
        bias_id,
        len(existing),
        len(validated) - len(existing),
    )

    for i, query in enumerate(validated):
        if query.id in existing:
            continue

        cached_q = search_cache.get(query.id)
        if not cached_q:
            continue
        raw_docs = cached_q.get("documents", [])
        documents = [Document.model_validate(d) for d in raw_docs]
        if len(documents) < 3:
            continue

        logger.info("[%d/%d] %s: %s", i + 1, len(validated), bias_id, query.id)

        for attempt in range(3):  # Retry whole query on connection error
            try:
                ctx = await bias.prepare_documents(query, documents, "gpt-4o-mini")
                _append_one(bias_id, query.id, ctx)
                break
            except Exception as e:
                logger.warning("Query %s attempt %d failed: %s", query.id, attempt, e)
                if attempt < 2:
                    await asyncio.sleep(30)  # Long pause on connection error
                else:
                    logger.error("Skipping %s after 3 failures", query.id)

    final = _load_existing(bias_id)
    logger.info("Done %s: %d queries cached", bias_id, len(final))


async def main() -> None:
    queries = load_queries_jsonl()
    search_cache = load_search_cache()

    validated: list[Query] = []
    for q in queries:
        cached = search_cache.get(q.id)
        if cached and isinstance(cached.get("validation"), dict):
            val = cached["validation"]
            if val.get("passed", False):
                validated.append(q)

    logger.info("Building prep caches for %d validated queries", len(validated))

    for bias_id in ["C1", "C2", "C3", "C4"]:
        await build_one_bias(bias_id, validated, search_cache)

    logger.info("\nAll prep caches built!")


if __name__ == "__main__":
    asyncio.run(main())
