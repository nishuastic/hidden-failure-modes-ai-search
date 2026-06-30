from __future__ import annotations

import json
from pathlib import Path  # noqa: TC003

from .models import LLMResponse, Query
from .utils import DATA_DIR, setup_logging

logger = setup_logging()

DEFAULT_QUERIES_PATH = DATA_DIR / "queries_c1_core.jsonl"


def load_queries_jsonl(path: Path = DEFAULT_QUERIES_PATH) -> list[Query]:
    queries: list[Query] = []
    with path.open() as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"Invalid JSON in {path} at line {line_number}: {exc}"
                raise ValueError(msg) from exc
            queries.append(Query.model_validate(payload))
    logger.info("Loaded %d queries from %s", len(queries), path)
    return queries


def save_results(results: list[LLMResponse], path: Path) -> None:
    """Save results to a JSONL file (append mode)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
    logger.info("Saved %d results to %s", len(results), path)


def load_checkpoint(path: Path) -> dict[str, LLMResponse]:
    """Load existing checkpoint results, keyed by sub_experiment:condition_name:query_id:model."""
    results: dict[str, LLMResponse] = {}
    if path.exists():
        with path.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    resp = LLMResponse.model_validate_json(line)
                    cond = resp.condition
                    key = (
                        f"{cond.sub_experiment}:{cond.condition_name}:{cond.query.id}:{resp.model}"
                    )
                    results[key] = resp
        logger.info("Loaded %d results from checkpoint %s", len(results), path)
    return results


def save_checkpoint(results: list[LLMResponse], path: Path) -> None:
    """Append results to checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in results:
            f.write(r.model_dump_json() + "\n")
