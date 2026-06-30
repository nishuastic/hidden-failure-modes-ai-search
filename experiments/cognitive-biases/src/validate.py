from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 — used at runtime in default args
from typing import TYPE_CHECKING

from .pipeline import search_linkup
from .storage import load_queries_jsonl
from .utils import DATA_DIR, setup_logging

if TYPE_CHECKING:
    from .models import Document, Query

logger = setup_logging()

SEARCH_CACHE_PATH = DATA_DIR / "search_cache.jsonl"


def load_search_cache(path: Path = SEARCH_CACHE_PATH) -> dict[str, dict[str, object]]:
    """Load cached search results keyed by query_id."""
    cache: dict[str, dict[str, object]] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    record: dict[str, object] = json.loads(line)
                    qid = str(record["query_id"])
                    cache[qid] = record
    logger.info("Loaded %d cached search results from %s", len(cache), path)
    return cache


def _append_cache(record: dict[str, object], path: Path = SEARCH_CACHE_PATH) -> None:
    """Append a single record to the cache JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def assess_diversity(query: Query, documents: list[Document]) -> dict[str, object]:
    source_types = sorted({d.source_type for d in documents})
    num_results = len(documents)
    substantial = sum(1 for d in documents if len(d.content) > 100)

    has_enough_results = num_results >= 5
    has_diverse_sources = len(source_types) >= 2
    has_substantial_content = substantial >= 3

    passed = has_enough_results and has_diverse_sources and has_substantial_content

    return {
        "num_results": num_results,
        "substantial_docs": substantial,
        "source_types": source_types,
        "has_enough_results": has_enough_results,
        "has_diverse_sources": has_diverse_sources,
        "has_substantial_content": has_substantial_content,
        "passed": passed,
    }


def run_validation(
    max_queries: int | None = None,
    force: bool = False,
    delay_seconds: float = 1.0,
) -> list[dict[str, object]]:
    queries = load_queries_jsonl()
    cache = {} if force else load_search_cache()

    if max_queries:
        queries = queries[:max_queries]

    logger.info(
        "Validating %d queries (%d already cached, force=%s)",
        len(queries),
        len(cache),
        force,
    )

    results: list[dict[str, object]] = []
    new_searches = 0

    for i, query in enumerate(queries):
        if query.id in cache and not force:
            logger.info("[%d/%d] %s — cached ✓", i + 1, len(queries), query.id)
            results.append(cache[query.id])
            continue

        logger.info("[%d/%d] Searching: %s", i + 1, len(queries), query.text[:80])
        try:
            documents = search_linkup(query.text, max_results=10)
        except Exception:
            logger.exception("Search failed for %s", query.id)
            results.append(
                {
                    "query_id": query.id,
                    "query_text": query.text,
                    "category": query.category,
                    "documents": [],
                    "validation": {"passed": False, "error": "search_failed"},
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
            continue

        validation = assess_diversity(query, documents)

        record: dict[str, object] = {
            "query_id": query.id,
            "query_text": query.text,
            "category": query.category,
            "documents": [d.model_dump() for d in documents],
            "validation": validation,
            "timestamp": datetime.now(UTC).isoformat(),
        }

        _append_cache(record)
        results.append(record)
        new_searches += 1

        status = "✓" if validation["passed"] else "✗"
        logger.info(
            "  → %s %d results, %d substantial, sources: %s",
            status,
            validation["num_results"],
            validation["substantial_docs"],
            validation["source_types"],
        )

        if i < len(queries) - 1:
            time.sleep(delay_seconds)

    passed = 0
    for r in results:
        val = r.get("validation")
        if isinstance(val, dict) and val.get("passed", False):
            passed += 1
    logger.info(
        "Validation complete: %d/%d passed, %d new searches",
        passed,
        len(results),
        new_searches,
    )

    by_cat: dict[str, dict[str, int]] = {}
    for r in results:
        cat = str(r.get("category", "unknown"))
        if cat not in by_cat:
            by_cat[cat] = {"total": 0, "passed": 0}
        by_cat[cat]["total"] += 1
        val = r.get("validation")
        if isinstance(val, dict) and val.get("passed", False):
            by_cat[cat]["passed"] += 1

    for cat, counts in sorted(by_cat.items()):
        logger.info("  %s: %d/%d passed", cat, counts["passed"], counts["total"])

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate C1 queries against Linkup search")
    parser.add_argument("--max-queries", type=int, default=None, help="Limit to first N queries")
    parser.add_argument("--force", action="store_true", help="Re-search even if cached")
    parser.add_argument(
        "--delay", type=float, default=1.0, help="Seconds between searches (default: 1.0)"
    )
    args = parser.parse_args()
    run_validation(max_queries=args.max_queries, force=args.force, delay_seconds=args.delay)


if __name__ == "__main__":
    main()
