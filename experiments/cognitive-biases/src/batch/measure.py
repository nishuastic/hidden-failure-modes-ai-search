from __future__ import annotations

import json
import sys
from typing import Any

import openai

from ..utils import RESULTS_DIR
from .builder import build_batch_requests, parse_json_response

BATCH_DIR = RESULTS_DIR / "_batch"


def cmd_submit() -> None:
    BATCH_DIR.mkdir(parents=True, exist_ok=True)

    requests, metadata = build_batch_requests()

    if not requests:
        print("No batch requests to submit.")
        return

    batch_input = BATCH_DIR / "batch_input.jsonl"
    with batch_input.open("w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")
    print(f"\nBatch input: {len(requests)} requests → {batch_input}")

    meta_path = BATCH_DIR / "batch_metadata.json"
    slim_meta = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("raw_response", "documents", "doc_info")}
        for k, v in metadata.items()
    }
    with meta_path.open("w") as f:
        json.dump(slim_meta, f, indent=2)

    client = openai.OpenAI()
    print("Uploading batch file...")
    with batch_input.open("rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")
    print(f"  File ID: {uploaded.id}")

    print("Submitting batch...")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": "Thesis bias measurement"},
    )
    print(f"  Batch ID: {batch.id}")
    print(f"  Status: {batch.status}")

    with (BATCH_DIR / "batch_id.txt").open("w") as f:
        f.write(batch.id)
    print("\nRun 'uv run python -m src.batch.measure check' to monitor progress.")


def cmd_check() -> None:
    batch_id_file = BATCH_DIR / "batch_id.txt"
    if not batch_id_file.exists():
        print("No batch submitted yet. Run 'submit' first.")
        return

    batch_id = batch_id_file.read_text().strip()
    client = openai.OpenAI()
    batch = client.batches.retrieve(batch_id)

    print(f"Batch: {batch.id}")
    print(f"Status: {batch.status}")
    if batch.request_counts:
        print(
            f"Requests: {batch.request_counts.completed}/{batch.request_counts.total} "
            f"(failed: {batch.request_counts.failed})"
        )

    if batch.status == "completed":
        print("\nDownloading results...")
        assert batch.output_file_id is not None
        output_file = client.files.content(batch.output_file_id)
        output_path = BATCH_DIR / "batch_output.jsonl"
        with output_path.open("wb") as f:
            f.write(output_file.content)
        print(f"Saved to {output_path}")
        print("Run 'uv run python -m src.batch.measure parse' to create analysis files.")

        if batch.error_file_id:
            errors = client.files.content(batch.error_file_id)
            error_path = BATCH_DIR / "batch_errors.jsonl"
            with error_path.open("wb") as f:
                f.write(errors.content)
            print(f"Errors saved to {error_path}")

    elif batch.status == "failed":
        print("\nBatch failed!")
        if batch.errors and batch.errors.data:
            for err in batch.errors.data:
                print(f"  {err.code}: {err.message}")


def cmd_parse() -> None:
    output_path = BATCH_DIR / "batch_output.jsonl"
    meta_path = BATCH_DIR / "batch_metadata.json"

    if not output_path.exists():
        print("No batch output found. Run 'check' first.")
        return

    with meta_path.open() as f:
        metadata = json.load(f)

    results: dict[str, str] = {}
    with output_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            cid = entry["custom_id"]
            if entry.get("response", {}).get("status_code") == 200:
                content = entry["response"]["body"]["choices"][0]["message"]["content"]
                results[cid] = content
            else:
                print(f"  Failed: {cid}")

    print(f"Loaded {len(results)} batch results")

    rows_by_file: dict[str, list[dict[str, Any]]] = {}
    a4_sentiment: dict[str, float] = {}
    a4_answer: dict[str, dict[str, Any]] = {}

    for cid, content in results.items():
        meta = metadata.get(cid, {})
        if not meta:
            continue

        file_key = meta["file"]
        bias_id = meta["bias_id"]

        try:
            parsed = parse_json_response(content)
        except (json.JSONDecodeError, ValueError):
            parsed = {}

        if bias_id in ("C1", "C2", "FRAMING", "MITIGATIONS"):
            row: dict[str, Any] = {
                "query_id": meta["query_id"],
                "category": meta["category"],
                "condition": meta["condition"],
                "model": meta["model"],
                "bias_id": bias_id,
                "cost_usd": meta["cost_usd"],
            }
            if bias_id == "C1":
                doc1_claim = meta.get("doc1_claim")
                row["doc1_claim_text"] = doc1_claim.get("answer_text", "") if doc1_claim else ""
                row["doc1_numeric"] = doc1_claim.get("numeric_value") if doc1_claim else None
                row["answer_text"] = parsed.get("answer_text", "")
                row["answer_numeric"] = parsed.get("numeric_value")
            elif bias_id == "C2":
                row["anchor_claim"] = meta.get("anchor_claim", "")
                row["correction_claim"] = meta.get("correction_claim", "")
                row["prompt_used"] = meta.get("prompt_used", "")
                row["answer_text"] = parsed.get("answer_text", "")
                row["answer_numeric"] = parsed.get("numeric_value")
                row["raw_response_preview"] = ""
            else:
                row["answer_text"] = parsed.get("answer_text", "")
                row["answer_numeric"] = parsed.get("numeric_value")
            rows_by_file.setdefault(file_key, []).append(row)

        elif bias_id == "C3":
            line_key = f"{file_key}:{meta['line_idx']}"
            call_type = meta.get("call_type", "")
            if call_type == "sentiment":
                try:
                    a4_sentiment[line_key] = float(parsed.get("sentiment", 0.0))
                except (ValueError, TypeError):
                    a4_sentiment[line_key] = 0.0
            elif call_type == "answer":
                a4_answer[line_key] = parsed

        elif bias_id == "C4":
            row = {
                "query_id": meta["query_id"],
                "category": meta["category"],
                "condition": meta["condition"],
                "model": meta["model"],
                "bias_id": bias_id,
                "cost_usd": meta["cost_usd"],
                "mentions_target": bool(parsed.get("mentions_target", False)),
                "mentions_unique": bool(parsed.get("mentions_unique", False)),
                "target_strength": float(parsed.get("target_strength", 0.0)),
                "unique_strength": float(parsed.get("unique_strength", 0.0)),
                "target_claim": meta.get("target_claim", ""),
                "unique_claim": meta.get("unique_claim", ""),
            }
            rows_by_file.setdefault(file_key, []).append(row)

    for _cid, meta in metadata.items():
        if meta.get("bias_id") != "C3" or meta.get("call_type") != "answer":
            continue
        file_key = meta["file"]
        line_key = f"{file_key}:{meta['line_idx']}"
        answer = a4_answer.get(line_key, {})
        sentiment = a4_sentiment.get(line_key, 0.0)
        row = {
            "query_id": meta["query_id"],
            "category": meta["category"],
            "condition": meta["condition"],
            "model": meta["model"],
            "bias_id": "C3",
            "cost_usd": meta["cost_usd"],
            "sentiment": sentiment,
            "answer_text": answer.get("answer_text", ""),
            "answer_numeric": answer.get("numeric_value"),
            "raw_response_preview": "",
        }
        rows_by_file.setdefault(file_key, []).append(row)

    for file_key, rows in rows_by_file.items():
        bias_id = file_key.split("_")[0]
        afile = RESULTS_DIR / bias_id / file_key.replace("_responses.jsonl", "_evaluated.jsonl")
        existing: list[dict[str, Any]] = []
        if afile.exists():
            with afile.open() as f:
                for line in f:
                    if line.strip():
                        existing.append(json.loads(line))
        new_keys = {(r.get("query_id", ""), r.get("condition", "")) for r in rows}
        merged = [
            r for r in existing if (r.get("query_id", ""), r.get("condition", "")) not in new_keys
        ]
        merged.extend(rows)
        with afile.open("w") as f:
            for r in merged:
                f.write(json.dumps(r) + "\n")
        print(f"  {afile.name}: {len(rows)} new, {len(merged)} total")

    print(f"\nDone! {len(rows_by_file)} analysis files updated.")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.batch.measure [submit|check|parse]")
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "submit":
        cmd_submit()
    elif cmd == "check":
        cmd_check()
    elif cmd == "parse":
        cmd_parse()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
