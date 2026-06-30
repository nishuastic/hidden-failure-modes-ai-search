from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from .models import Query, SearchResult

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS collection_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    cycle_id INTEGER,
    queries_total INTEGER,
    queries_ok INTEGER DEFAULT 0,
    queries_err INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS queries (
    query_id TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    query_category TEXT NOT NULL,
    source_dataset TEXT NOT NULL,
    source_example_id TEXT,
    source_paper_url TEXT,
    provenance_mode TEXT NOT NULL,
    gold_answer_type TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    answer_regime TEXT NOT NULL,
    expected_drift_driver TEXT NOT NULL,
    update_cadence_days INTEGER,
    inclusion_rationale TEXT NOT NULL,
    exclusion_notes TEXT
);

CREATE TABLE IF NOT EXISTS results (
    result_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES collection_runs(run_id),
    collected_at TEXT NOT NULL,
    api TEXT NOT NULL,
    query_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_category TEXT NOT NULL,
    rank INTEGER NOT NULL,
    url TEXT,
    title TEXT,
    snippet TEXT,
    raw_json TEXT
);

CREATE TABLE IF NOT EXISTS errors (
    error_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES collection_runs(run_id),
    occurred_at TEXT NOT NULL,
    api TEXT NOT NULL,
    query_id TEXT,
    error_type TEXT NOT NULL,
    error_message TEXT,
    retry_count INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_results_api_query ON results(api, query_id);
CREATE INDEX IF NOT EXISTS idx_results_collected ON results(collected_at);
CREATE INDEX IF NOT EXISTS idx_results_category ON results(query_category);
CREATE INDEX IF NOT EXISTS idx_queries_category ON queries(query_category);
CREATE INDEX IF NOT EXISTS idx_runs_cycle ON collection_runs(cycle_id);
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    """Initialize the SQLite database with the required schema.

    Creates the database file and parent directories if they don't exist.
    Returns an open connection with WAL mode and foreign keys enabled.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    conn.commit()
    logger.info("Database initialized at %s", db_path)
    return conn


def create_run(conn: sqlite3.Connection, queries_total: int, cycle_id: int) -> int:
    """Create a new collection run entry and return its run_id."""
    now = datetime.now(UTC).isoformat()
    cursor = conn.execute(
        """INSERT INTO collection_runs (started_at, status, cycle_id, queries_total)
           VALUES (?, 'running', ?, ?)""",
        (now, cycle_id, queries_total),
    )
    conn.commit()
    run_id = cursor.lastrowid
    assert run_id is not None
    logger.info("Created collection run %d (cycle %d, %d queries)", run_id, cycle_id, queries_total)
    return run_id


def upsert_query_metadata(conn: sqlite3.Connection, query: Query) -> None:
    """Persist the curated query metadata for reproducibility."""
    conn.execute(
        """INSERT INTO queries
           (query_id, query_text, query_category, source_dataset, source_example_id,
            source_paper_url, provenance_mode, gold_answer_type, expected_answer,
            answer_regime, expected_drift_driver, update_cadence_days,
            inclusion_rationale, exclusion_notes)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(query_id) DO UPDATE SET
             query_text = excluded.query_text,
             query_category = excluded.query_category,
             source_dataset = excluded.source_dataset,
             source_example_id = excluded.source_example_id,
             source_paper_url = excluded.source_paper_url,
             provenance_mode = excluded.provenance_mode,
             gold_answer_type = excluded.gold_answer_type,
             expected_answer = excluded.expected_answer,
             answer_regime = excluded.answer_regime,
             expected_drift_driver = excluded.expected_drift_driver,
             update_cadence_days = excluded.update_cadence_days,
             inclusion_rationale = excluded.inclusion_rationale,
             exclusion_notes = excluded.exclusion_notes
        """,
        (
            query.id,
            query.query,
            query.category,
            query.source_dataset,
            query.source_example_id,
            query.source_paper_url,
            query.provenance_mode,
            query.gold_answer_type,
            query.expected_answer,
            query.answer_regime,
            query.expected_drift_driver,
            query.update_cadence_days,
            query.inclusion_rationale,
            query.exclusion_notes,
        ),
    )
    conn.commit()


def save_results(
    conn: sqlite3.Connection,
    run_id: int,
    api: str,
    query_id: str,
    query_text: str,
    query_category: str,
    results: list[SearchResult],
    raw_json: str,
) -> None:
    """Save search results for a single query from a single API."""
    now = datetime.now(UTC).isoformat()

    rows = [
        (
            run_id,
            now,
            api,
            query_id,
            query_text,
            query_category,
            r.rank,
            r.url,
            r.title,
            r.snippet,
            raw_json if r.rank == 1 else None,  # Store raw JSON only once per query
        )
        for r in results
    ]

    conn.executemany(
        """INSERT INTO results
           (run_id, collected_at, api, query_id, query_text, query_category,
            rank, url, title, snippet, raw_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    conn.commit()


def save_error(
    conn: sqlite3.Connection,
    run_id: int,
    api: str,
    query_id: str | None,
    error_type: str,
    error_message: str,
    retry_count: int = 0,
) -> None:
    """Log an error that occurred during collection."""
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """INSERT INTO errors
           (run_id, occurred_at, api, query_id, error_type, error_message, retry_count)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (run_id, now, api, query_id, error_type, error_message, retry_count),
    )
    conn.commit()


def finish_run(
    conn: sqlite3.Connection,
    run_id: int,
    status: str,
    queries_ok: int,
    queries_err: int,
) -> None:
    """Mark a collection run as finished."""
    now = datetime.now(UTC).isoformat()
    conn.execute(
        """UPDATE collection_runs
           SET finished_at = ?, status = ?, queries_ok = ?, queries_err = ?
           WHERE run_id = ?""",
        (now, status, queries_ok, queries_err, run_id),
    )
    conn.commit()
    logger.info(
        "Run %d finished: status=%s, ok=%d, err=%d", run_id, status, queries_ok, queries_err
    )


def get_last_run_date(conn: sqlite3.Connection) -> datetime | None:
    """Get the start time of the most recent successful collection run."""
    cursor = conn.execute(
        """SELECT started_at FROM collection_runs
           WHERE status = 'completed'
           ORDER BY started_at DESC LIMIT 1"""
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return datetime.fromisoformat(row[0])


def cycle_already_collected(conn: sqlite3.Connection, cycle_id: int) -> bool:
    """Check if a successful run already exists for the given cycle."""
    cursor = conn.execute(
        """SELECT COUNT(*) FROM collection_runs
           WHERE cycle_id = ? AND status = 'completed'""",
        (cycle_id,),
    )
    count = cursor.fetchone()[0]
    return count > 0  # type: ignore[no-any-return]


def get_run_summary(conn: sqlite3.Connection, run_id: int) -> dict[str, object]:
    """Get a summary dict of a collection run for status logging."""
    cursor = conn.execute(
        """SELECT run_id, started_at, finished_at, status, cycle_id,
                  queries_total, queries_ok, queries_err
           FROM collection_runs WHERE run_id = ?""",
        (run_id,),
    )
    row = cursor.fetchone()
    if row is None:
        return {"error": f"Run {run_id} not found"}
    return {
        "run_id": row[0],
        "started_at": row[1],
        "finished_at": row[2],
        "status": row[3],
        "cycle_id": row[4],
        "queries_total": row[5],
        "queries_ok": row[6],
        "queries_err": row[7],
    }
