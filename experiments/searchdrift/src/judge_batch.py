from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sqlite3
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

_RAG_SYSTEM = RAG_SYSTEM
_RAG_USER_TMPL = RAG_USER_TMPL
_JUDGE_SYSTEM = JUDGE_SYSTEM
_JUDGE_USER_TMPL = JUDGE_USER_TMPL


def _make_batch_request(custom_id: str, system: str, user: str, max_tokens: int) -> dict:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": JUDGE_MODEL,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        },
    }


def load_snippets(db_path: Path) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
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
            r.snippet
        FROM results r
        JOIN queries q ON r.query_id = q.query_id
        WHERE r.api IN ('exa', 'linkup', 'serper', 'tavily', 'parallel')
          AND r.snippet IS NOT NULL AND r.snippet != ''
          AND r.rank <= {TOP_K_SNIPPETS}
        ORDER BY r.api, r.query_id, cycle_date, r.rank
        """,
        conn,
    )
    conn.close()
    return df


def load_existing_keys(raw_path: Path) -> set[tuple[str, str, str, str]]:
    keys: set[tuple[str, str, str, str]] = set()
    if raw_path.exists():
        with open(raw_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    keys.add((r["api"], r["query_id"], r["cycle_from"], r["cycle_to"]))
                except json.JSONDecodeError:
                    pass
    return keys


def gen_submit(db_path: Path, out_dir: Path) -> None:
    """Phase 1: submit generation batch for all pairs not yet judged."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    existing_keys = load_existing_keys(out_dir / "judge_raw.jsonl")
    logger.info("%d pairs already judged — will skip", len(existing_keys))

    df = load_snippets(db_path)
    requests: list[dict] = []
    pair_meta: list[dict] = []  # metadata for each pair (for phase 2 assembly)

    grouped = df.groupby(["api", "query_id"])
    for (api, query_id), grp in grouped:
        category = grp["query_category"].iloc[0]
        query_text = grp["query_text"].iloc[0]
        expected_drift_driver = grp["expected_drift_driver"].iloc[0]
        answer_regime = grp["answer_regime"].iloc[0]

        cycle_snippets: dict[str, list[str]] = {}
        for cycle_date, cgrp in grp.groupby("cycle_date"):
            snippets = cgrp.sort_values("rank")["snippet"].tolist()
            cycle_snippets[str(cycle_date)] = snippets

        available_cycles = sorted(cycle_snippets.keys())
        for i in range(len(available_cycles) - 1):
            c1, c2 = available_cycles[i], available_cycles[i + 1]
            if (api, query_id, c1, c2) in existing_keys:
                continue

            formatted_a = "\n\n".join(f"[{j + 1}] {s}" for j, s in enumerate(cycle_snippets[c1]))
            formatted_b = "\n\n".join(f"[{j + 1}] {s}" for j, s in enumerate(cycle_snippets[c2]))
            sep = "|"
            custom_a = f"{api}{sep}{query_id}{sep}{c1}{sep}{c2}{sep}gen_a"
            custom_b = f"{api}{sep}{query_id}{sep}{c1}{sep}{c2}{sep}gen_b"

            requests.append(
                _make_batch_request(
                    custom_a,
                    _RAG_SYSTEM,
                    _RAG_USER_TMPL.format(query=query_text, snippets=formatted_a),
                    256,
                )
            )
            requests.append(
                _make_batch_request(
                    custom_b,
                    _RAG_SYSTEM,
                    _RAG_USER_TMPL.format(query=query_text, snippets=formatted_b),
                    256,
                )
            )

            pair_meta.append(
                {
                    "api": api,
                    "query_id": query_id,
                    "category": category,
                    "expected_drift_driver": expected_drift_driver,
                    "answer_regime": answer_regime,
                    "query_text": query_text,
                    "cycle_from": c1,
                    "cycle_to": c2,
                }
            )

    logger.info("Preparing %d batch gen requests for %d pairs", len(requests), len(pair_meta))

    # Save pair metadata for phase 2
    meta_path = out_dir / "batch_pair_meta.jsonl"
    with open(meta_path, "w") as f:
        for m in pair_meta:
            f.write(json.dumps(m) + "\n")

    # Write JSONL batch file
    batch_input_path = out_dir / "batch_gen_input.jsonl"
    with open(batch_input_path, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    # Upload and submit
    with open(batch_input_path, "rb") as f:
        batch_file = client.files.create(file=f, purpose="batch")
    logger.info("Uploaded batch file: %s", batch_file.id)

    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    batch_id_path = out_dir / "batch_gen_id.txt"
    batch_id_path.write_text(batch.id)
    logger.info("Submitted gen batch: %s — status: %s", batch.id, batch.status)
    print(f"Generation batch submitted: {batch.id}")
    print("Check status: python -m src.judge_batch --phase gen_collect")


def gen_collect(out_dir: Path) -> None:
    """Phase 1b: collect generation batch results (supports single ID or multi-chunk IDs)."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # Support both single batch_gen_id.txt and multi-chunk batch_gen_chunk_ids.txt
    chunk_ids_path = out_dir / "batch_gen_chunk_ids.txt"
    single_id_path = out_dir / "batch_gen_id.txt"

    if chunk_ids_path.exists():
        batch_ids = [
            line.strip() for line in chunk_ids_path.read_text().splitlines() if line.strip()
        ]
    elif single_id_path.exists():
        batch_ids = [single_id_path.read_text().strip()]
    else:
        raise FileNotFoundError("No gen batch ID found — run --phase gen_submit first")

    gen_answers_path = out_dir / "gen_answers.jsonl"
    all_done = True

    with open(gen_answers_path, "wb") as out_f:
        for batch_id in batch_ids:
            batch = client.batches.retrieve(batch_id)
            logger.info(
                "Batch %s: %s (%s/%s)",
                batch_id,
                batch.status,
                batch.request_counts.completed,
                batch.request_counts.total,
            )

            if batch.status not in ("completed", "failed", "expired", "cancelled"):
                print(
                    f"  {batch_id}: NOT READY ({batch.status} —"
                    f" {batch.request_counts.completed}/{batch.request_counts.total})"
                )
                all_done = False
                continue

            if batch.output_file_id is None:
                print(f"  {batch_id}: FAILED — no output file (status: {batch.status})")
                continue

            content = client.files.content(batch.output_file_id)
            out_f.write(content.read())
            print(f"  {batch_id}: collected ({batch.request_counts.completed} results)")

    if not all_done:
        print("\nSome batches not ready yet. Re-run --phase gen_collect to check again.")
        return

    with open(gen_answers_path) as f:
        lines = [line for line in f if line.strip()]
    logger.info("Collected %d gen results total", len(lines))
    print(f"\nTotal generation results collected: {len(lines)} -> {gen_answers_path}")
    print("Next: python -m src.judge_batch --phase judge_submit")


def judge_submit(out_dir: Path) -> None:
    """Phase 2: build judge batch from gen results and submit."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    gen_answers_path = out_dir / "gen_answers.jsonl"
    meta_path = out_dir / "batch_pair_meta.jsonl"
    if not gen_answers_path.exists():
        raise FileNotFoundError("No gen_answers.jsonl — run gen_collect first")

    # Load gen answers indexed by custom_id
    gen_map: dict[str, str] = {}
    with open(gen_answers_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cid = r.get("custom_id", "")
            if r.get("error") is None and r.get("response"):
                choices = r["response"]["body"].get("choices", [])
                if choices:
                    gen_map[cid] = choices[0]["message"]["content"] or ""

    # Load pair metadata
    pair_meta: list[dict] = []
    with open(meta_path) as f:
        for line in f:
            if line.strip():
                pair_meta.append(json.loads(line))

    sep = "|"
    requests: list[dict] = []
    skipped = 0
    for m in pair_meta:
        api, qid, c1, c2 = m["api"], m["query_id"], m["cycle_from"], m["cycle_to"]
        key_a = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}gen_a"
        key_b = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}gen_b"
        answer_a = gen_map.get(key_a)
        answer_b = gen_map.get(key_b)
        if not answer_a or not answer_b:
            skipped += 1
            continue

        custom_judge = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}judge"
        user_content = _JUDGE_USER_TMPL.format(
            query=m["query_text"],
            date_a=c1,
            answer_a=answer_a,
            date_b=c2,
            answer_b=answer_b,
        )
        requests.append(_make_batch_request(custom_judge, _JUDGE_SYSTEM, user_content, 150))

    logger.info(
        "Submitting %d judge requests (skipped %d with missing gen outputs)", len(requests), skipped
    )

    batch_input_path = out_dir / "batch_judge_input.jsonl"
    with open(batch_input_path, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    with open(batch_input_path, "rb") as f:
        batch_file = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    batch_id_path = out_dir / "batch_judge_id.txt"
    batch_id_path.write_text(batch.id)
    logger.info("Submitted judge batch: %s", batch.id)
    print(f"Judge batch submitted: {batch.id}")
    print("Check status: python -m src.judge_batch --phase judge_collect")


def judge_collect(out_dir: Path) -> None:
    """Phase 3: collect judge batch, merge with gen results, write judge_raw.jsonl."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    batch_id_path = out_dir / "batch_judge_id.txt"
    if not batch_id_path.exists():
        raise FileNotFoundError("No judge batch ID — run --phase judge_submit first")

    batch_id = batch_id_path.read_text().strip()
    batch = client.batches.retrieve(batch_id)
    logger.info(
        "Judge batch %s: %s (%s/%s)",
        batch_id,
        batch.status,
        batch.request_counts.completed,
        batch.request_counts.total,
    )

    if batch.status not in ("completed", "failed", "expired", "cancelled"):
        print(
            f"Batch not ready: {batch.status}"
            f" ({batch.request_counts.completed}/{batch.request_counts.total})"
        )
        print("Retry: python -m src.judge_batch --phase judge_collect")
        return

    if batch.output_file_id is None:
        raise RuntimeError(f"Batch {batch_id} has no output")

    content = client.files.content(batch.output_file_id)
    judge_output_path = out_dir / "batch_judge_output.jsonl"
    with open(judge_output_path, "wb") as f:
        f.write(content.read())

    # Load judge outputs
    judge_map: dict[str, dict] = {}
    with open(judge_output_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cid = r.get("custom_id", "")
            if r.get("error") is None and r.get("response"):
                choices = r["response"]["body"].get("choices", [])
                if choices:
                    raw = choices[0]["message"]["content"] or ""
                    try:
                        parsed = json.loads(raw.strip())
                        judge_map[cid] = {
                            "verdict": parsed.get("verdict", "unknown"),
                            "change_type": parsed.get("change_type", "unknown"),
                            "reason": parsed.get("reason", ""),
                        }
                    except json.JSONDecodeError:
                        judge_map[cid] = {
                            "verdict": "parse_error",
                            "change_type": "unknown",
                            "reason": raw[:200],
                        }

    # Load gen answers
    gen_answers_path = out_dir / "gen_answers.jsonl"
    gen_map: dict[str, str] = {}
    with open(gen_answers_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cid = r.get("custom_id", "")
            if r.get("error") is None and r.get("response"):
                choices = r["response"]["body"].get("choices", [])
                if choices:
                    gen_map[cid] = choices[0]["message"]["content"] or ""

    # Load pair metadata
    meta_path = out_dir / "batch_pair_meta.jsonl"
    pair_meta: list[dict] = []
    with open(meta_path) as f:
        for line in f:
            if line.strip():
                pair_meta.append(json.loads(line))

    # Load existing judged keys to avoid duplicates
    raw_path = out_dir / "judge_raw.jsonl"
    existing_keys = load_existing_keys(raw_path)

    sep = "|"
    new_records = 0
    with open(raw_path, "a") as out_f:
        for m in pair_meta:
            api, qid, c1, c2 = m["api"], m["query_id"], m["cycle_from"], m["cycle_to"]
            if (api, qid, c1, c2) in existing_keys:
                continue

            key_a = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}gen_a"
            key_b = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}gen_b"
            key_j = f"{api}{sep}{qid}{sep}{c1}{sep}{c2}{sep}judge"

            answer_a = gen_map.get(key_a, "")
            answer_b = gen_map.get(key_b, "")
            jresult = judge_map.get(key_j)
            if not answer_a or not answer_b or not jresult:
                continue

            record = {
                **m,
                "answer_a": answer_a,
                "answer_b": answer_b,
                "verdict": jresult["verdict"],
                "change_type": jresult["change_type"],
                "reason": jresult["reason"],
            }
            out_f.write(json.dumps(record) + "\n")
            new_records += 1

    logger.info("Wrote %d new records to judge_raw.jsonl", new_records)
    print(f"Added {new_records} new judged pairs to {raw_path}")
    print("Next: python -m src.judge_batch --summarize")


def summarize(out_dir: Path) -> None:
    """Generate summary tables from judge_raw.jsonl (same format as judge.py)."""
    raw_path = out_dir / "judge_raw.jsonl"
    all_records: list[dict] = []
    with raw_path.open() as f:
        for line in f:
            if line.strip():
                with contextlib.suppress(json.JSONDecodeError):
                    all_records.append(json.loads(line))

    if not all_records:
        print("No records found in judge_raw.jsonl")
        return

    records_df = pd.DataFrame(all_records)

    # Filter to reliable APIs only for summary
    reliable = {"exa", "linkup", "serper", "tavily"}
    reliable_df = records_df[records_df["api"].isin(reliable)]

    # Summary per (api, category)
    summary = records_df.groupby(["api", "category", "verdict"]).size().reset_index(name="count")
    summary.to_csv(out_dir / "judge_summary.csv", index=False)

    # Cross-tab
    crosstab = (
        records_df.groupby(["expected_drift_driver", "verdict", "change_type"])
        .size()
        .reset_index(name="count")
    )
    crosstab.to_csv(out_dir / "judge_crosstab.csv", index=False)

    crosstab_api = (
        records_df.groupby(["api", "expected_drift_driver", "verdict", "change_type"])
        .size()
        .reset_index(name="count")
    )
    crosstab_api.to_csv(out_dir / "judge_crosstab_by_api.csv", index=False)

    # Human-readable summary
    txt_lines = ["SearchDrift LLM Judge Summary (Batch Run)", "=" * 60, ""]

    total_pairs = len(reliable_df)
    total_diff = (reliable_df["verdict"] == "different").sum()
    txt_lines.append(f"Total reliable-API pairs judged: {total_pairs}")
    diff_pct = total_diff / total_pairs * 100
    txt_lines.append(f"Overall different rate: {total_diff}/{total_pairs} = {diff_pct:.1f}%")
    txt_lines.append("")

    for api in sorted(reliable_df["api"].unique()):
        sub = reliable_df[reliable_df["api"] == api]
        txt_lines.append(f"API: {api}  ({len(sub)} pairs)")
        counts = sub["verdict"].value_counts()
        pct = counts / len(sub) * 100
        for v in ["same", "partial", "different"]:
            n = counts.get(v, 0)
            p = pct.get(v, 0.0)
            txt_lines.append(f"  {v:12s}: {n:5d}  ({p:.1f}%)")
        txt_lines.append("")

    txt_lines += [
        "Cross-tab: drift driver x verdict x change_type (reliable APIs)",
        "-" * 60,
        "",
    ]
    for driver in sorted(reliable_df["expected_drift_driver"].unique()):
        sub = reliable_df[reliable_df["expected_drift_driver"] == driver]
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
                    txt_lines.append(f"    {ct}: {len(ctsub)}  ({ctpct:.1f}% of all pairs)")
        txt_lines.append("")

    txt = "\n".join(txt_lines)
    (out_dir / "judge_summary.txt").write_text(txt)
    print(txt)


def auto_phase(db_path: Path, out_dir: Path) -> None:
    """Auto-detect which phase to run based on existing state files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_id_path = out_dir / "batch_gen_id.txt"
    gen_answers_path = out_dir / "gen_answers.jsonl"
    judge_id_path = out_dir / "batch_judge_id.txt"
    judge_output_path = out_dir / "batch_judge_output.jsonl"

    if judge_output_path.exists():
        print("Judge output already collected. Running summarize.")
        summarize(out_dir)
    elif judge_id_path.exists():
        print("Judge batch submitted. Attempting to collect...")
        judge_collect(out_dir)
    elif gen_answers_path.exists():
        print("Gen answers collected. Submitting judge batch...")
        judge_submit(out_dir)
    elif gen_id_path.exists():
        print("Gen batch submitted. Attempting to collect gen results...")
        gen_collect(out_dir)
    else:
        print("No state found. Submitting gen batch...")
        gen_submit(db_path, out_dir)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="SearchDrift Batch API judge pipeline")
    parser.add_argument(
        "--phase",
        choices=["gen_submit", "gen_collect", "judge_submit", "judge_collect"],
        help="Explicit phase to run (default: auto-detect)",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Generate summary tables from current judge_raw.jsonl",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        summarize(args.out)
    elif args.phase == "gen_submit":
        gen_submit(args.db, args.out)
    elif args.phase == "gen_collect":
        gen_collect(args.out)
    elif args.phase == "judge_submit":
        judge_submit(args.out)
    elif args.phase == "judge_collect":
        judge_collect(args.out)
    else:
        auto_phase(args.db, args.out)


if __name__ == "__main__":
    main()
