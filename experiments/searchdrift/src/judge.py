from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sqlite3
import time
from pathlib import Path

import openai
import pandas as pd

from .prompts import JUDGE_SYSTEM, JUDGE_USER_TMPL, RAG_SYSTEM, RAG_USER_TMPL
from .utils import SEARCHDRIFT_ROOT, setup_logging

logger = logging.getLogger(__name__)

DB_PATH = SEARCHDRIFT_ROOT / "data" / "searchdrift.db"
OUT_DIR = SEARCHDRIFT_ROOT / "results"
JUDGE_MODEL = "gpt-4o-mini"
TOP_K_SNIPPETS = 3
RELIABLE_APIS = {"exa", "linkup", "serper", "tavily"}

_RAG_SYSTEM = RAG_SYSTEM
_RAG_USER_TMPL = RAG_USER_TMPL
_JUDGE_SYSTEM = JUDGE_SYSTEM
_JUDGE_USER_TMPL = JUDGE_USER_TMPL


def _call_openai_sync(
    messages: list[dict[str, str]],
    model: str = JUDGE_MODEL,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_retries: int = 5,
) -> tuple[str, int, int]:
    """Call OpenAI synchronously. Returns (content, input_tokens, output_tokens)."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            usage = resp.usage
            return (
                content,
                (usage.prompt_tokens if usage else 0),
                (usage.completion_tokens if usage else 0),
            )
        except openai.RateLimitError:
            wait = 2**attempt
            logger.warning("Rate limit hit, retrying in %ds (attempt %d)", wait, attempt + 1)
            time.sleep(wait)
        except openai.APIError as exc:
            logger.error("OpenAI API error: %s", exc)
            raise
    raise RuntimeError(f"OpenAI failed after {max_retries} retries")


def load_snippets(db_path: Path, dates: list[str] | None = None) -> pd.DataFrame:
    """Load top-K snippets per (api, query_id, cycle_date), joined with query metadata.

    If dates is provided, filter to only those dates.
    """
    conn = sqlite3.connect(db_path)
    date_filter = ""
    if dates:
        placeholders = ",".join(f"'{d}'" for d in dates)
        date_filter = f"AND date(r.collected_at) IN ({placeholders})"

    df = pd.read_sql_query(
        f"""
        SELECT
            r.api,
            r.query_id,
            r.query_text,
            r.query_category,
            q.expected_drift_driver,
            q.answer_regime,
            date(r.collected_at) AS cycle_date,
            r.rank,
            r.snippet,
            r.title,
            r.url
        FROM results r
        JOIN queries q ON r.query_id = q.query_id
        WHERE r.api IN ('exa', 'linkup', 'serper', 'tavily', 'parallel')
          AND r.snippet IS NOT NULL AND r.snippet != ''
          AND r.rank <= {TOP_K_SNIPPETS}
          {date_filter}
        ORDER BY r.api, r.query_id, cycle_date, r.rank
        """,
        conn,
    )
    conn.close()
    logger.info("Loaded %d snippet rows for judge pipeline", len(df))
    return df


def generate_answer(query: str, snippets: list[str]) -> tuple[str, int, int]:
    """Generate a RAG answer from top-K snippets. Returns (answer, in_tok, out_tok)."""
    formatted = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(snippets))
    messages = [
        {"role": "system", "content": _RAG_SYSTEM},
        {"role": "user", "content": _RAG_USER_TMPL.format(query=query, snippets=formatted)},
    ]
    return _call_openai_sync(messages, max_tokens=256)


def judge_answers(
    query: str, answer_a: str, answer_b: str, date_a: str, date_b: str
) -> tuple[str, str, str, int, int]:
    """Compare two RAG answers. Returns (verdict, change_type, reason, in_tok, out_tok)."""
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {
            "role": "user",
            "content": _JUDGE_USER_TMPL.format(
                query=query,
                date_a=date_a,
                answer_b=answer_b,
                date_b=date_b,
                answer_a=answer_a,
            ),
        },
    ]
    content, in_tok, out_tok = _call_openai_sync(messages, max_tokens=150)
    try:
        parsed = json.loads(content.strip())
        verdict = parsed.get("verdict", "unknown")
        change_type = parsed.get("change_type", "unknown")
        reason = parsed.get("reason", "")
    except json.JSONDecodeError:
        logger.warning("Judge returned non-JSON: %s", content[:120])
        verdict = "parse_error"
        change_type = "unknown"
        reason = content[:200]
    return verdict, change_type, reason, in_tok, out_tok


def _process_pair(
    api: str,
    query_id: str,
    category: str,
    expected_drift_driver: str,
    answer_regime: str,
    query_text: str,
    c1: str,
    c2: str,
    snippets_c1: list[str],
    snippets_c2: list[str],
) -> dict | None:
    try:
        answer_a, in_a, out_a = generate_answer(query_text, snippets_c1)
        answer_b, in_b, out_b = generate_answer(query_text, snippets_c2)
        verdict, change_type, reason, in_j, out_j = judge_answers(
            query_text, answer_a, answer_b, c1, c2
        )
    except Exception as exc:
        logger.error("Failed (%s, %s, %s→%s): %s", api, query_id, c1, c2, exc)
        return None
    return {
        "api": api,
        "query_id": query_id,
        "category": category,
        "expected_drift_driver": expected_drift_driver,
        "answer_regime": answer_regime,
        "query_text": query_text,
        "cycle_from": c1,
        "cycle_to": c2,
        "answer_a": answer_a,
        "answer_b": answer_b,
        "verdict": verdict,
        "change_type": change_type,
        "reason": reason,
        "_tok": (in_a + in_b + in_j, out_a + out_b + out_j),
    }


def run(
    db_path: Path = DB_PATH,
    out_dir: Path = OUT_DIR,
    dates: list[str] | None = None,
    concurrency: int = 1,
) -> None:
    import concurrent.futures
    import threading

    setup_logging()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_snippets(db_path, dates=dates)
    cycles = sorted(df["cycle_date"].unique())
    logger.info("Running judge on cycles: %s", cycles)

    raw_path = out_dir / "judge_raw.jsonl"

    existing_keys: set[tuple[str, str, str, str]] = set()
    if raw_path.exists():
        with raw_path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    existing_keys.add((r["api"], r["query_id"], r["cycle_from"], r["cycle_to"]))
                except json.JSONDecodeError:
                    pass
        logger.info("Resuming: %d already-judged pairs skipped", len(existing_keys))

    # Build work items
    work: list[tuple] = []
    grouped = df.groupby(["api", "query_id"])
    for (api, query_id), grp in grouped:
        category = grp["query_category"].iloc[0]
        query_text = grp["query_text"].iloc[0]
        expected_drift_driver = grp["expected_drift_driver"].iloc[0]
        answer_regime = grp["answer_regime"].iloc[0]
        cycle_snippets: dict[str, list[str]] = {}
        for cycle_date, cgrp in grp.groupby("cycle_date"):
            cycle_snippets[str(cycle_date)] = cgrp.sort_values("rank")["snippet"].tolist()
        for i, c1 in enumerate(sorted(cycle_snippets)[:-1]):
            c2 = sorted(cycle_snippets)[i + 1]
            if (api, query_id, c1, c2) not in existing_keys:
                work.append(
                    (
                        api,
                        query_id,
                        category,
                        expected_drift_driver,
                        answer_regime,
                        query_text,
                        c1,
                        c2,
                        cycle_snippets[c1],
                        cycle_snippets[c2],
                    )
                )

    pairs_total = len(work)
    logger.info("Total pairs to judge: %d (concurrency=%d)", pairs_total, concurrency)

    total_in_tok = 0
    total_out_tok = 0
    processed = 0
    lock = threading.Lock()

    with (
        raw_path.open("a") as out_f,
        concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex,
    ):
        futures = {ex.submit(_process_pair, *w): w for w in work}
        for fut in concurrent.futures.as_completed(futures):
            result = fut.result()
            if result is None:
                continue
            in_tok, out_tok = result.pop("_tok")
            with lock:
                total_in_tok += in_tok
                total_out_tok += out_tok
                processed += 1
                out_f.write(json.dumps(result) + "\n")
                out_f.flush()
                if processed % 50 == 0:
                    cost = (total_in_tok * 0.15 + total_out_tok * 0.60) / 1_000_000
                    logger.info("Processed %d/%d | cost $%.4f", processed, pairs_total, cost)

    # Summarise
    all_records: list[dict] = []
    with raw_path.open() as f:
        for line in f:
            with contextlib.suppress(json.JSONDecodeError):
                all_records.append(json.loads(line))

    if not all_records:
        logger.warning("No judge records found — nothing to summarise")
        return

    records_df = pd.DataFrame(all_records)

    # Basic verdict summary per (api, category)
    summary = records_df.groupby(["api", "category", "verdict"]).size().reset_index(name="count")
    summary_path = out_dir / "judge_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Cross-tab: verdict x change_type x expected_drift_driver
    # Key thesis table: for stable queries (index_noise driver),
    # how much is content_change vs framing_change?
    crosstab = (
        records_df.groupby(["expected_drift_driver", "verdict", "change_type"])
        .size()
        .reset_index(name="count")
    )
    crosstab_path = out_dir / "judge_crosstab.csv"
    crosstab.to_csv(crosstab_path, index=False)

    # Per-API cross-tab for completeness
    crosstab_api = (
        records_df.groupby(["api", "expected_drift_driver", "verdict", "change_type"])
        .size()
        .reset_index(name="count")
    )
    crosstab_api_path = out_dir / "judge_crosstab_by_api.csv"
    crosstab_api.to_csv(crosstab_api_path, index=False)

    # Human-readable output
    txt_lines = ["SearchDrift LLM Judge Summary", "=" * 60, ""]

    for api in sorted(records_df["api"].unique()):
        sub = records_df[records_df["api"] == api]
        txt_lines.append(f"API: {api}  ({len(sub)} pairs judged)")
        counts = sub["verdict"].value_counts()
        pct = counts / len(sub) * 100
        for v in ["same", "partial", "different"]:
            n = counts.get(v, 0)
            p = pct.get(v, 0.0)
            txt_lines.append(f"  {v:12s}: {n:4d}  ({p:.1f}%)")
        txt_lines.append("")

    txt_lines += [
        "Cross-tab: drift driver x verdict x change_type",
        "-" * 60,
        "(Key finding: for index_noise queries, content_change = spurious failure)",
        "",
    ]
    for driver in sorted(records_df["expected_drift_driver"].unique()):
        sub = records_df[records_df["expected_drift_driver"] == driver]
        total = len(sub)
        txt_lines.append(f"Driver: {driver}  ({total} pairs)")
        for v in ["same", "partial", "different"]:
            vsub = sub[sub["verdict"] == v]
            if vsub.empty:
                continue
            vpct = len(vsub) / total * 100
            txt_lines.append(f"  {v} ({len(vsub)}, {vpct:.1f}%):")
            for ct in ["n/a", "framing_change", "content_change"]:
                ctsub = vsub[vsub["change_type"] == ct]
                if not ctsub.empty:
                    ctpct = len(ctsub) / total * 100
                    txt_lines.append(f"    └ {ct}: {len(ctsub)}  ({ctpct:.1f}% of all pairs)")
        txt_lines.append("")

    total_cost = (total_in_tok * 0.15 + total_out_tok * 0.60) / 1_000_000
    txt_lines.append(
        f"Tokens: {total_in_tok:,} in / {total_out_tok:,} out | Cost: ${total_cost:.4f}"
    )

    txt = "\n".join(txt_lines)
    txt_path = out_dir / "judge_summary.txt"
    txt_path.write_text(txt)
    print(txt)
    logger.info("Saved judge results to %s", out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="SearchDrift LLM judge pipeline")
    parser.add_argument(
        "--dates",
        nargs="+",
        metavar="YYYY-MM-DD",
        help="Restrict to specific cycle dates (e.g. --dates 2026-04-10 2026-04-13)",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Number of parallel pairs to process"
    )
    args = parser.parse_args()
    run(db_path=args.db, out_dir=args.out, dates=args.dates, concurrency=args.concurrency)


if __name__ == "__main__":
    main()
