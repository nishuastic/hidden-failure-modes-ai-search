import os
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv(next(p for p in Path(__file__).resolve().parents if (p / ".git").exists()) / ".env")
client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

RESULTS = "results"
POLL_INTERVAL = 60  # seconds

with Path(f"{RESULTS}/batch_gen_chunk_ids.txt").open() as _fh:
    chunk_ids = _fh.read().splitlines()


def get_status(bid: str) -> tuple[str, int, int]:
    b = client.batches.retrieve(bid)
    return b.status, b.request_counts.completed, b.request_counts.total


def wait_for_completion(bid: str) -> str:
    """Poll until batch is done. Returns final status."""
    while True:
        status, done, total = get_status(bid)
        print(f"  {bid}: {status} ({done}/{total})", flush=True)
        if status in ("completed", "failed", "expired", "cancelled"):
            return status
        time.sleep(POLL_INTERVAL)


def submit_chunk(chunk_idx: int) -> str:
    chunk_path = f"{RESULTS}/batch_gen_chunk_{chunk_idx:02d}.jsonl"
    with open(chunk_path, "rb") as f:
        bf = client.files.create(file=f, purpose="batch")
    b = client.batches.create(
        input_file_id=bf.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(f"  Submitted chunk {chunk_idx:02d}: {b.id} ({b.status})", flush=True)
    return b.id


# Build current state: which chunks are done, which failed, which pending
print("=== Current batch state ===")
final_ids = list(chunk_ids)  # will be updated with new IDs for resubmitted chunks
failed_indices = []

for i, bid in enumerate(chunk_ids):
    status, done, total = get_status(bid)
    print(f"Chunk {i:02d}: {status} ({done}/{total})")
    if status == "failed":
        failed_indices.append(i)

print(f"\n{len(failed_indices)} chunks to resubmit: {failed_indices}")
print("Waiting for in-progress chunks, then resubmitting failed ones sequentially...\n")

# Wait for all non-failed chunks to finish first
for i, bid in enumerate(chunk_ids):
    if i in failed_indices:
        continue
    status, done, total = get_status(bid)
    if status not in ("completed", "failed", "expired", "cancelled"):
        print(f"Waiting for chunk {i:02d} ({bid})...")
        final = wait_for_completion(bid)
        print(f"  Chunk {i:02d} done: {final}")

# Now resubmit failed chunks one at a time
for i in failed_indices:
    print(f"\nSubmitting chunk {i:02d}...")
    new_id = submit_chunk(i)
    final_ids[i] = new_id
    print(f"  Waiting for chunk {i:02d}...")
    final = wait_for_completion(new_id)
    print(f"  Chunk {i:02d} done: {final}")

# Save updated IDs
with open(f"{RESULTS}/batch_gen_chunk_ids.txt", "w") as f:
    f.write("\n".join(final_ids))

print("\n=== All chunks submitted and completed ===")
print("Run: uv run python -m src.judge_batch --phase gen_collect")
