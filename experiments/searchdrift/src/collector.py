from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.apis.base import SearchAPIAdapter

# Ensure the package can be imported regardless of how the script is invoked
_SCRIPT_DIR = Path(__file__).resolve().parent
_SEARCHDRIFT_ROOT = _SCRIPT_DIR.parent
_PROJECT_ROOT = _SEARCHDRIFT_ROOT.parent.parent

if str(_SEARCHDRIFT_ROOT) not in sys.path:
    sys.path.insert(0, str(_SEARCHDRIFT_ROOT))

from src.models import Query  # noqa: E402
from src.storage import (  # noqa: E402
    create_run,
    cycle_already_collected,
    finish_run,
    get_run_summary,
    init_db,
    save_error,
    save_results,
    upsert_query_metadata,
)
from src.utils import SEARCHDRIFT_ROOT, setup_logging  # noqa: E402

logger = logging.getLogger(__name__)

# Data collection started on this date — used for cycle_id calculation
START_DATE = date(2026, 4, 8)

# Paths
DB_PATH = SEARCHDRIFT_ROOT / "data" / "searchdrift.db"
QUERIES_PATH = SEARCHDRIFT_ROOT / "data" / "queries.jsonl"
STATUS_PATH = SEARCHDRIFT_ROOT / "data" / "collection_status.jsonl"

# Concurrency parameters
MAX_CONCURRENT_PER_PROVIDER = 3

# Error patterns that indicate the provider is dead for this run (quota, billing, auth).
# No point retrying or continuing with remaining queries.
FATAL_ERROR_PATTERNS = (
    "UsageLimitExceeded",
    "usage limit",
    "rate limit",
    "quota exceeded",
    "billing",
    "payment required",
    "account suspended",
    "unauthorized",
    "authentication failed",
    "invalid api key",
    "forbidden",
)


FATAL_HTTP_STATUS_CODES = frozenset({401, 402, 403})


def _is_fatal_provider_error(exc: Exception) -> bool:
    """Check if an error means the provider is dead for this entire run."""
    # Check HTTP status code directly (httpx or any exc with status_code attr)
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in FATAL_HTTP_STATUS_CODES:
        return True

    # Check error class name and message for known fatal patterns
    exc_type = type(exc).__name__.lower()
    exc_msg = str(exc).lower()
    combined = f"{exc_type}: {exc_msg}"
    return any(pattern.lower() in combined for pattern in FATAL_ERROR_PATTERNS)


def load_queries() -> list[Query]:
    """Load and validate the curated query set from queries.jsonl."""
    if not QUERIES_PATH.exists():
        msg = f"Queries file not found: {QUERIES_PATH}"
        raise FileNotFoundError(msg)

    queries: list[Query] = []
    with QUERIES_PATH.open() as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"{QUERIES_PATH}:{line_number}: invalid JSON: {exc}"
                raise ValueError(msg) from exc
            if not isinstance(raw, dict):
                msg = f"{QUERIES_PATH}:{line_number}: expected object, got {type(raw).__name__}"
                raise ValueError(msg)
            queries.append(Query.from_dict(raw))

    _validate_query_set(queries)
    logger.info("Loaded %d queries from %s", len(queries), QUERIES_PATH)
    return queries


def _validate_query_set(queries: list[Query]) -> None:
    """Validate dataset-level invariants before any API collection starts."""
    if len(queries) != 100:
        msg = f"Expected 100 queries, found {len(queries)}"
        raise ValueError(msg)

    ids = [query.id for query in queries]
    if len(ids) != len(set(ids)):
        duplicates = [query_id for query_id, count in Counter(ids).items() if count > 1]
        msg = f"Duplicate query IDs found: {duplicates}"
        raise ValueError(msg)

    normalized_queries = [query.query.strip().casefold() for query in queries]
    if len(normalized_queries) != len(set(normalized_queries)):
        duplicates = [text for text, count in Counter(normalized_queries).items() if count > 1]
        msg = f"Duplicate query texts found: {duplicates}"
        raise ValueError(msg)

    category_counts = Counter(query.category for query in queries)
    if category_counts != Query.EXPECTED_CATEGORY_COUNTS:
        msg = (
            "Dataset category counts do not match expected design: "
            f"{dict(category_counts)} vs {Query.EXPECTED_CATEGORY_COUNTS}"
        )
        raise ValueError(msg)

    benchmark_backed = sum(query.source_dataset != "manual_original" for query in queries)
    if benchmark_backed < 70:
        msg = f"Expected at least 70 benchmark-backed queries, found {benchmark_backed}"
        raise ValueError(msg)


def get_cycle_id(today: date | None = None) -> int:
    """Calculate the 3-day cycle ID from the start date."""
    if today is None:
        today = date.today()
    delta = (today - START_DATE).days
    if delta < 0:
        return 0
    return delta // 3


def init_adapters() -> list[SearchAPIAdapter]:
    """Initialize all available API adapters.

    Adapters that fail to initialize (e.g., missing API key) are skipped
    with a warning rather than failing the entire collection run.
    """
    from src.apis import ALL_ADAPTERS

    active: list[SearchAPIAdapter] = []
    for adapter_cls in ALL_ADAPTERS:
        try:
            adapter = adapter_cls()
            active.append(adapter)
            logger.info("Initialized adapter: %s", adapter.name)
        except Exception as exc:
            logger.warning("Failed to initialize %s: %s", adapter_cls.__name__, exc)
    return active


def _serialize_results(results: list[object]) -> str:
    """Serialize search results to JSON for raw storage."""
    return json.dumps(
        [
            {"url": r.url, "title": r.title, "snippet": r.snippet, "rank": r.rank}  # type: ignore[attr-defined]
            for r in results
        ]
    )


async def _search_one(
    adapter: SearchAPIAdapter,
    query: Query,
) -> tuple[Query, list[object], str] | tuple[Query, Exception]:
    """Run a single query against a single adapter."""
    try:
        results = await asyncio.to_thread(adapter.search, query.query, 10)
        raw_json = _serialize_results(results)
        return (query, results, raw_json)
    except Exception as exc:
        return (query, exc)


async def collect_for_api(
    adapter: SearchAPIAdapter,
    queries: list[Query],
    conn: object,
    run_id: int,
) -> tuple[int, int]:
    """Run queries against a single API in batches of MAX_CONCURRENT_PER_PROVIDER.

    Only 3 queries are ever in-flight at once per provider.
    If a fatal error (quota, auth, billing) is hit, remaining queries are skipped.
    Returns (ok_count, err_count) for this API.
    """
    api_name = adapter.name

    logger.info(
        "--- Collecting from %s (%d queries, %d per batch) ---",
        api_name,
        len(queries),
        MAX_CONCURRENT_PER_PROVIDER,
    )

    ok_count = 0
    err_count = 0
    skipped_count = 0
    killed = False

    for batch_start in range(0, len(queries), MAX_CONCURRENT_PER_PROVIDER):
        if killed:
            skipped_count += len(queries) - batch_start
            break

        batch = queries[batch_start : batch_start + MAX_CONCURRENT_PER_PROVIDER]
        batch_results = await asyncio.gather(*[_search_one(adapter, q) for q in batch])

        for result in batch_results:
            if len(result) == 3:
                query, search_results, raw_json = result  # type: ignore[misc]
                save_results(
                    conn,  # type: ignore[arg-type]
                    run_id=run_id,
                    api=api_name,
                    query_id=query.id,
                    query_text=query.query,
                    query_category=query.category,
                    results=search_results,
                    raw_json=raw_json,
                )
                ok_count += 1
                logger.debug("OK: %s / %s (%s)", api_name, query.id, query.query[:50])
            else:
                query, exc = result  # type: ignore[misc]
                err_count += 1
                error_type = type(exc).__name__
                error_message = str(exc)[:500]

                if _is_fatal_provider_error(exc):
                    logger.error(
                        "FATAL: %s killed — %s: %s (skipping remaining queries)",
                        api_name,
                        error_type,
                        error_message,
                    )
                    killed = True
                else:
                    logger.error(
                        "FAIL: %s / %s: %s: %s",
                        api_name,
                        query.id,
                        error_type,
                        error_message,
                    )

                save_error(
                    conn,  # type: ignore[arg-type]
                    run_id=run_id,
                    api=api_name,
                    query_id=query.id,
                    error_type=error_type,
                    error_message=error_message,
                    retry_count=3,
                )

    if skipped_count:
        logger.warning("%s: %d queries skipped (provider killed)", api_name, skipped_count)
    logger.info("%s: %d ok, %d errors, %d skipped", api_name, ok_count, err_count, skipped_count)
    return ok_count, err_count


def append_status(run_summary: dict[str, object]) -> None:
    """Append run summary to the JSONL status log."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_PATH, "a") as f:
        f.write(json.dumps(run_summary, default=str) + "\n")


TEST_QUERIES_PER_CATEGORY = 2


def _sample_test_queries(queries: list[Query]) -> list[Query]:
    """Pick TEST_QUERIES_PER_CATEGORY queries from each category for test runs."""
    by_category: dict[str, list[Query]] = {}
    for q in queries:
        by_category.setdefault(q.category, []).append(q)
    sampled: list[Query] = []
    for cat in sorted(by_category):
        sampled.extend(by_category[cat][:TEST_QUERIES_PER_CATEGORY])
    return sampled


async def async_main(*, test_mode: bool = False) -> None:
    """Async entry point for scheduled data collection."""
    setup_logging()
    mode_label = "TEST" if test_mode else "PRODUCTION"
    logger.info("=" * 60)
    logger.info(
        "SearchDrift Collection Starting [%s] (async, %d concurrent/provider)",
        mode_label,
        MAX_CONCURRENT_PER_PROVIDER,
    )
    logger.info("=" * 60)

    all_queries = load_queries()
    queries = _sample_test_queries(all_queries) if test_mode else all_queries
    if test_mode:
        logger.info("TEST MODE: using %d queries (2 per category)", len(queries))

    conn = init_db(DB_PATH)

    for query in queries:
        upsert_query_metadata(conn, query)

    cycle_id = -1 if test_mode else get_cycle_id()
    logger.info("Today: %s | Cycle ID: %d", date.today().isoformat(), cycle_id)

    if not test_mode and cycle_already_collected(conn, cycle_id):
        logger.info("Cycle %d already collected successfully. Skipping.", cycle_id)
        conn.close()
        return

    adapters = init_adapters()
    if not adapters:
        logger.error("No API adapters could be initialized. Aborting.")
        conn.close()
        return

    total_query_api_pairs = len(queries) * len(adapters)
    run_id = create_run(conn, queries_total=total_query_api_pairs, cycle_id=cycle_id)

    t0 = time.monotonic()
    api_tasks = [collect_for_api(adapter, queries, conn, run_id) for adapter in adapters]
    api_results = await asyncio.gather(*api_tasks)
    elapsed = time.monotonic() - t0

    total_ok = sum(ok for ok, _ in api_results)
    total_err = sum(err for _, err in api_results)

    status = "completed" if total_ok > 0 else "failed"
    finish_run(conn, run_id, status=status, queries_ok=total_ok, queries_err=total_err)

    summary = get_run_summary(conn, run_id)
    summary["adapters_active"] = [a.name for a in adapters]
    summary["elapsed_seconds"] = round(elapsed, 1)
    append_status(summary)

    conn.close()
    logger.info("=" * 60)
    logger.info(
        "Collection complete in %.1fs: %d ok, %d errors across %d APIs",
        elapsed,
        total_ok,
        total_err,
        len(adapters),
    )
    logger.info("=" * 60)


def main() -> None:
    """Sync entry point — runs the async collector."""
    test_mode = "--test" in sys.argv
    asyncio.run(async_main(test_mode=test_mode))


if __name__ == "__main__":
    main()
