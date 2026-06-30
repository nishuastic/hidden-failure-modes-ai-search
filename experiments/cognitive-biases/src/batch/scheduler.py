#!/usr/bin/env python3
"""Automated batch measurement scheduler.

Single script that handles the full cycle:
1. Check if a previous batch is done → parse results if so
2. Find any new unmeasured result files
3. Submit a new batch if there's work to do

Designed to run via cron every 3 hours. Idempotent — safe to run anytime.

Usage:
    uv run python batch_scheduler.py          # Run one cycle
    uv run python batch_scheduler.py --once   # Same thing (explicit)
"""

from __future__ import annotations

import json
from datetime import datetime

import openai

from ..utils import RESULTS_DIR
from .builder import build_batch_requests, find_unmeasured
from .measure import BATCH_DIR, cmd_parse

LOG_FILE = RESULTS_DIR / "_batch" / "scheduler.log"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as f:
        f.write(line + "\n")


def get_active_batch() -> tuple[str | None, str | None]:
    """Return (batch_id, status) if there's an active batch, else (None, None)."""
    batch_id_file = BATCH_DIR / "batch_id.txt"
    if not batch_id_file.exists():
        return None, None

    batch_id = batch_id_file.read_text().strip()
    if not batch_id:
        return None, None

    client = openai.OpenAI()
    try:
        batch = client.batches.retrieve(batch_id)
        return batch.id, batch.status
    except Exception as e:
        log(f"Error checking batch {batch_id}: {e}")
        return batch_id, "unknown"


def download_and_parse(batch_id: str) -> bool:
    """Download batch results and parse into analysis files."""
    client = openai.OpenAI()
    batch = client.batches.retrieve(batch_id)

    if batch.status != "completed":
        return False

    log(f"Downloading results for batch {batch_id}...")
    if batch.request_counts:
        log(
            f"  Completed: {batch.request_counts.completed}/{batch.request_counts.total}, "
            f"Failed: {batch.request_counts.failed}"
        )

    if batch.output_file_id:
        output = client.files.content(batch.output_file_id)
        output_path = BATCH_DIR / "batch_output.jsonl"
        with output_path.open("wb") as f:
            f.write(output.content)
        log(f"  Output saved to {output_path}")

    if batch.error_file_id:
        errors = client.files.content(batch.error_file_id)
        error_path = BATCH_DIR / "batch_errors.jsonl"
        with error_path.open("wb") as f:
            f.write(errors.content)
        log(f"  Errors saved to {error_path}")

    cmd_parse()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for fname in ["batch_input.jsonl", "batch_output.jsonl", "batch_metadata.json", "batch_id.txt"]:
        src = BATCH_DIR / fname
        if src.exists():
            dst = BATCH_DIR / f"{ts}_{fname}"
            src.rename(dst)

    log(f"Batch {batch_id} archived as {ts}_*")
    return True


def submit_new_batch() -> str | None:
    """Submit a new batch for unmeasured results. Returns batch_id or None."""
    unmeasured = find_unmeasured()
    if not unmeasured:
        log("No unmeasured result files. Nothing to do.")
        return None

    log(f"Found {len(unmeasured)} unmeasured result files")

    requests, metadata = build_batch_requests()

    if not requests:
        log("No LLM requests needed.")
        return None

    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    batch_input = BATCH_DIR / "batch_input.jsonl"
    with batch_input.open("w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    meta_path = BATCH_DIR / "batch_metadata.json"
    slim_meta = {}
    for k, v in metadata.items():
        slim = {
            kk: vv for kk, vv in v.items() if kk not in ("raw_response", "documents", "doc_info")
        }
        slim_meta[k] = slim
    with meta_path.open("w") as f:
        json.dump(slim_meta, f, indent=2)

    client = openai.OpenAI()

    with batch_input.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")

    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": f"Thesis bias measurement - {len(requests)} requests"},
    )

    with (BATCH_DIR / "batch_id.txt").open("w") as f:
        f.write(batch.id)

    log(f"Submitted batch {batch.id}: {len(requests)} requests")
    return batch.id


def run_cycle() -> None:
    """Run one scheduler cycle."""
    log("=" * 50)
    log("BATCH SCHEDULER CYCLE START")

    batch_id, status = get_active_batch()

    if batch_id:
        log(f"Existing batch {batch_id}: {status}")

        if status == "completed":
            download_and_parse(batch_id)
            # Fall through to check for new work

        elif status in ("validating", "in_progress", "finalizing"):
            log(f"Batch still running ({status}). Will check again next cycle.")
            return

        elif status in ("failed", "expired", "cancelled"):
            log(f"Batch {status}. Archiving and moving on.")
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            for fname in ["batch_input.jsonl", "batch_metadata.json", "batch_id.txt"]:
                src = BATCH_DIR / fname
                if src.exists():
                    src.rename(BATCH_DIR / f"{ts}_{fname}")
            # Fall through to resubmit

        else:
            log(f"Unknown status '{status}'. Skipping this cycle.")
            return

    new_id = submit_new_batch()
    if new_id:
        log(f"New batch submitted: {new_id}")
    else:
        log("No new work. Scheduler idle.")

    log("CYCLE COMPLETE")
    log("=" * 50)


if __name__ == "__main__":
    run_cycle()
