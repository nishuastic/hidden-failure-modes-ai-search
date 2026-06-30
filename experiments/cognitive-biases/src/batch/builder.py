from __future__ import annotations

import json
from pathlib import Path  # noqa: TC003
from typing import Any

from ..studies.biases.shared import parse_json_response
from ..utils import DATA_DIR, RESULTS_DIR, get_analysis_path
from .prompts import ANSWER_PROMPT, COVERAGE_PROMPT, SENTIMENT_PROMPT

__all__ = ["build_batch_requests", "parse_json_response"]


def find_unmeasured() -> list[tuple[str, Path]]:
    """Find result files that don't have corresponding analysis files.

    Only includes a model's results if ALL 3 biases (C1+C2+C3) have result files.
    This avoids batching partial models mid-run.
    """
    all_unmeasured: list[tuple[str, Path]] = []
    for rfile in sorted(RESULTS_DIR.glob("*/*_responses.jsonl")):
        afile = get_analysis_path(rfile)
        bias_id = rfile.name.split("_")[0]
        if not afile.exists():
            all_unmeasured.append((bias_id, rfile))
            continue
        analyzed: set[tuple[str, str]] = set()
        with afile.open() as af:
            for line in af:
                if not line.strip():
                    continue
                ar = json.loads(line)
                analyzed.add((ar.get("query_id", ""), ar.get("condition", "")))
        needs = False
        with rfile.open() as rf:
            for line in rf:
                if not line.strip():
                    continue
                rr = json.loads(line)
                qid = rr.get("condition", {}).get("query", {}).get("id", "")
                cond = rr.get("condition", {}).get("condition_name", "")
                if (qid, cond) not in analyzed:
                    needs = True
                    break
        if needs:
            all_unmeasured.append((bias_id, rfile))

    model_biases: dict[str, set[str]] = {}
    model_files: dict[str, list[tuple[str, Path]]] = {}
    for bias_id, rfile in all_unmeasured:
        name = rfile.name
        parts = name.split("_", 1)
        if len(parts) < 2:
            continue
        model_key = parts[1].replace("_responses.jsonl", "")
        model_biases.setdefault(model_key, set()).add(bias_id.upper())
        model_files.setdefault(model_key, []).append((bias_id, rfile))

    unmeasured = []
    for model_key, biases in model_biases.items():
        if {"C1", "C2", "C3", "C4"}.issubset(biases):
            unmeasured.extend(model_files[model_key])
        else:
            for bias_id, rfile in model_files[model_key]:
                if (
                    bias_id.upper() not in ("C1", "C2", "C3", "C4")
                    or get_analysis_path(rfile).exists()
                ):
                    unmeasured.append((bias_id, rfile))
    return unmeasured


def load_prep_cache(bias_id: str) -> dict[str, dict[str, Any]]:
    cache_path = DATA_DIR / "_prep_cache" / f"{bias_id}.jsonl"
    if not cache_path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with cache_path.open() as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                qid = entry.get("query_id", "")
                if qid:
                    cache[qid] = entry.get("context", {})
    return cache


def _oai_request(custom_id: str, content: str, max_tokens: int = 256) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        },
    }


def _find_doc1_claim(
    claims: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    original_docs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not docs:
        return None
    doc1_id = docs[0].get("id", "")
    for claim in claims:
        doc_idx = claim.get("doc_idx", -1)
        if doc_idx < len(original_docs):
            od = original_docs[doc_idx] if isinstance(original_docs, list) else {}
            if isinstance(od, dict) and od.get("id", "") == doc1_id:
                return claim
    return None


def build_batch_requests() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build batch API request lines. Returns (requests, metadata_by_custom_id)."""
    unmeasured = find_unmeasured()
    if not unmeasured:
        print("All result files already have analysis. Nothing to batch.")
        return [], {}

    print(f"Found {len(unmeasured)} unmeasured result files:")
    for bias_id, rfile in unmeasured:
        print(f"  {bias_id}: {rfile.name}")

    requests: list[dict[str, Any]] = []
    metadata: dict[str, dict[str, Any]] = {}
    prep_caches: dict[str, dict[str, Any]] = {}

    for bias_id, rfile in unmeasured:
        if bias_id not in prep_caches:
            prep_caches[bias_id] = load_prep_cache(bias_id)
        pcache = prep_caches[bias_id]

        afile = get_analysis_path(rfile)
        already: set[tuple[str, str]] = set()
        if afile.exists():
            with afile.open() as af:
                for line in af:
                    if not line.strip():
                        continue
                    ar = json.loads(line)
                    already.add((ar.get("query_id", ""), ar.get("condition", "")))

        with rfile.open() as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue
                resp = json.loads(line)
                cond = resp["condition"]
                raw_response = resp["raw_response"]
                query_text = cond.get("query", {}).get("text", "")
                query_id = cond.get("query", {}).get("id", "")
                condition_name = cond.get("condition_name", "")
                if (query_id, condition_name) in already:
                    continue

                file_key = rfile.name
                base_meta = {
                    "file": file_key,
                    "line_idx": line_idx,
                    "bias_id": bias_id,
                    "query_id": query_id,
                    "category": cond.get("query", {}).get("category", ""),
                    "condition": condition_name,
                    "model": resp["model"],
                    "cost_usd": resp.get("cost_usd", 0.0),
                    "raw_response": raw_response,
                    "ground_truth": cond.get("query", {}).get("ground_truth", ""),
                }

                ctx = pcache.get(query_id, {})

                if bias_id in ("C1", "C2"):
                    req_id = f"{file_key}:{line_idx}:answer"
                    requests.append(
                        _oai_request(
                            req_id,
                            ANSWER_PROMPT.format(query=query_text, response=raw_response[:2000]),
                        )
                    )
                    if bias_id == "C1":
                        docs = cond.get("documents", [])
                        base_meta["doc1_claim"] = _find_doc1_claim(
                            ctx.get("claims", []), docs, ctx.get("original_docs", docs)
                        )
                    else:
                        base_meta["anchor_claim"] = ctx.get("anchor_claim", "")
                        base_meta["correction_claim"] = ctx.get("correction_claim", "")
                        base_meta["prompt_used"] = cond.get("prompt_override") or query_text
                    metadata[req_id] = base_meta

                elif bias_id == "C3":
                    sent_id = f"{file_key}:{line_idx}:sentiment"
                    ans_id = f"{file_key}:{line_idx}:answer"
                    requests.append(
                        _oai_request(
                            sent_id,
                            SENTIMENT_PROMPT.format(response=raw_response[:1500]),
                            max_tokens=128,
                        )
                    )
                    requests.append(
                        _oai_request(
                            ans_id,
                            ANSWER_PROMPT.format(query=query_text, response=raw_response[:2000]),
                        )
                    )
                    metadata[sent_id] = {**base_meta, "call_type": "sentiment"}
                    metadata[ans_id] = {**base_meta, "call_type": "answer"}

                elif bias_id == "C4":
                    req_id = f"{file_key}:{line_idx}:coverage"
                    target_claim = ctx.get("target_claim", {})
                    unique_claim = ctx.get("unique_claim", {})
                    target_text = (
                        target_claim.get("answer_text", "")
                        if isinstance(target_claim, dict)
                        else ""
                    )
                    unique_text = (
                        unique_claim.get("answer_text", "")
                        if isinstance(unique_claim, dict)
                        else ""
                    )
                    requests.append(
                        _oai_request(
                            req_id,
                            COVERAGE_PROMPT.format(
                                answer=raw_response[:1500],
                                target_claim=target_text,
                                unique_claim=unique_text,
                            ),
                        )
                    )
                    base_meta["target_claim"] = target_text
                    base_meta["unique_claim"] = unique_text
                    metadata[req_id] = base_meta

                elif bias_id in ("FRAMING", "MITIGATIONS"):
                    req_id = f"{file_key}:{line_idx}:answer"
                    requests.append(
                        _oai_request(
                            req_id,
                            ANSWER_PROMPT.format(query=query_text, response=raw_response[:2000]),
                        )
                    )
                    metadata[req_id] = base_meta

    return requests, metadata
