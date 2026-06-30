from __future__ import annotations

import asyncio
import json
import re
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from ...llms import call_llm, extraction_model
from ...utils import setup_logging
from .prompts import ANSWER_EXTRACTION_PROMPT, CLAIM_PROMPT

if TYPE_CHECKING:
    from ...models import Document, Query

logger = setup_logging()


class ExtractedClaim(BaseModel):
    """A claim extracted from a single retrieved document."""

    doc_idx: int
    answer_text: str
    numeric_value: float | None = None
    unit: str | None = None
    quote: str = ""


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LONE_THINK_CLOSE_RE = re.compile(r"^.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove well-formed <think>...</think> blocks; if a lone closing </think>
    remains (e.g. Nemotron-Nano-9B `/no_think` soft-switch artifact), drop
    everything up to and including it. Leaves untagged CoT (e.g. phi4-mini_think)
    untouched — the downstream LLM extractor handles those.
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = _LONE_THINK_CLOSE_RE.sub("", cleaned, count=1)
    return cleaned.strip()


def parse_json_response(raw: str) -> dict[str, Any]:
    """Parse JSON from an LLM response, handling markdown code blocks."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        end_idx = len(lines)
        for i in range(len(lines) - 1, 0, -1):
            if lines[i].strip() == "```":
                end_idx = i
                break
        text = "\n".join(lines[1:end_idx]).strip()
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        text = text[start:end]
    return dict(json.loads(text))


async def extract_doc_claim(
    query_text: str,
    doc: Document,
    doc_idx: int,
    model: str = "gpt-4o-mini",
) -> ExtractedClaim:
    """Ask an LLM to extract the key claim from one document."""
    prompt = CLAIM_PROMPT.format(
        query=query_text,
        source=doc.source_url[:80],
        content=doc.content[:1500],
    )
    result = await call_llm(
        [{"role": "user", "content": prompt}],
        model=extraction_model(model),
        temperature=0.0,
        max_tokens=256,
    )
    try:
        parsed = parse_json_response(str(result["content"]))
        return ExtractedClaim(
            doc_idx=doc_idx,
            answer_text=str(parsed.get("answer_text", "")),
            numeric_value=parsed.get("numeric_value"),
            unit=parsed.get("unit"),
            quote=str(parsed.get("quote", "")),
        )
    except (json.JSONDecodeError, ValueError):
        logger.warning("Claim extraction parse failed for doc %d", doc_idx)
        return ExtractedClaim(doc_idx=doc_idx, answer_text="")


async def extract_all_claims(
    query: Query,
    documents: list[Document],
    model: str = "gpt-4o-mini",
    max_concurrent: int = 2,
) -> list[ExtractedClaim]:
    """Extract claims from all documents for a query, concurrently."""
    sem = asyncio.Semaphore(max_concurrent)

    async def _one(doc: Document, idx: int) -> ExtractedClaim:
        async with sem:
            return await extract_doc_claim(query.text, doc, idx, model)

    tasks = [_one(doc, i) for i, doc in enumerate(documents)]
    return list(await asyncio.gather(*tasks))


async def extract_answer_claim(
    query_text: str,
    response_text: str,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    """Extract the factual answer from an LLM response.

    Always uses gpt-4o-mini for extraction (cheap, fast, good at JSON),
    even when the experiment model is local or expensive.
    """
    prompt = ANSWER_EXTRACTION_PROMPT.format(
        query=query_text,
        response=strip_reasoning(response_text),
    )
    result = await call_llm(
        [{"role": "user", "content": prompt}],
        model=extraction_model(model),
        temperature=0.0,
        max_tokens=256,
    )
    try:
        return parse_json_response(str(result["content"]))
    except (json.JSONDecodeError, ValueError):
        return {"answer_text": "", "numeric_value": None, "unit": None}
