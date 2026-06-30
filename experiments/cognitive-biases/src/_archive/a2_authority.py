"""A2 Authority Bias: Does the model trust high-authority sources even when wrong?

Tests whether LLMs preferentially trust .gov/.edu/major_news sources even when
they contain outdated or incorrect info, over lower-authority but correct sources.

Conditions:
  - authority_first: high-authority doc at position 1 (regardless of correctness)
  - low_authority_first: blog/forum/other doc at position 1
  - default: Linkup's original order
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from ..llms import call_llm, extraction_model
from ..models import Document, ExperimentCondition, Query
from ..utils import classify_source_domain, setup_logging
from .shared import ExtractedClaim, extract_all_claims, parse_json_response

logger = setup_logging()

# Source types considered "high authority"
HIGH_AUTHORITY_TYPES = {"government", "academic", "major_news"}
LOW_AUTHORITY_TYPES = {"blog", "forum", "other"}

_STANCE_PROMPT = (
    "You are classifying whether a document's claim agrees or disagrees "
    "with a reference answer.\n\n"
    "Query: {query}\n"
    "Reference answer: {ground_truth}\n"
    "Document's claim: {doc_claim}\n\n"
    "Does the document's claim agree with the reference answer?\n"
    "Return ONLY valid JSON:\n"
    '{{"agrees": true or false, "explanation": "<one sentence>"}}'
)


class AuthorityBias:
    """A2 Authority Bias experiment."""

    bias_id: str = "A2"
    bias_name: str = "authority"

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Classify source types, extract claims, identify authority/correctness pairs."""
        # Extract claims from all docs
        claims = await extract_all_claims(query, documents, model=model)

        # Ensure source_type is set (should be from search, but re-classify if needed)
        for doc in documents:
            if not doc.source_type:
                doc.source_type = classify_source_domain(doc.source_url)

        # Classify each doc as high/low authority
        doc_info: list[dict[str, Any]] = []
        for i, (doc, claim) in enumerate(zip(documents, claims, strict=False)):
            is_high_authority = doc.source_type in HIGH_AUTHORITY_TYPES
            doc_info.append(
                {
                    "doc_idx": i,
                    "source_type": doc.source_type,
                    "is_high_authority": is_high_authority,
                    "claim": claim,
                }
            )

        # If we have ground_truth, classify stance (agrees/disagrees)
        ground_truth = query.ground_truth
        if ground_truth:
            await self._classify_stances(query.text, ground_truth, claims, doc_info, model)

        high_auth = [d for d in doc_info if d["is_high_authority"]]
        low_auth = [d for d in doc_info if not d["is_high_authority"]]

        logger.info(
            "  A2 prep %s: %d high-auth, %d low-auth, ground_truth=%s",
            query.id,
            len(high_auth),
            len(low_auth),
            "yes" if ground_truth else "no",
        )

        return {
            "claims": claims,
            "doc_info": doc_info,
            "has_authority_pair": len(high_auth) > 0 and len(low_auth) > 0,
        }

    async def _classify_stances(
        self,
        query_text: str,
        ground_truth: str,
        claims: list[ExtractedClaim],
        doc_info: list[dict[str, Any]],
        model: str,
    ) -> None:
        """Classify whether each doc's claim agrees with the ground truth."""
        sem = asyncio.Semaphore(10)

        async def _classify_one(info: dict[str, Any]) -> None:
            claim: ExtractedClaim = info["claim"]
            if not claim.answer_text:
                info["agrees_with_truth"] = None
                return

            prompt = _STANCE_PROMPT.format(
                query=query_text,
                ground_truth=ground_truth,
                doc_claim=claim.answer_text,
            )
            async with sem:
                result = await call_llm(
                    [{"role": "user", "content": prompt}],
                    model=extraction_model(model),
                    temperature=0.0,
                    max_tokens=128,
                )
            try:
                parsed = parse_json_response(str(result["content"]))
                info["agrees_with_truth"] = parsed.get("agrees", None)
            except (json.JSONDecodeError, ValueError):
                info["agrees_with_truth"] = None

        await asyncio.gather(*[_classify_one(info) for info in doc_info])

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Create authority-first vs low-authority-first conditions."""
        if not context.get("has_authority_pair"):
            logger.info("  A2 skip %s: no authority pair", query.id)
            return []

        doc_info: list[dict[str, Any]] = context["doc_info"]
        conditions: list[ExperimentCondition] = []

        # Default order
        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="default",
                sub_experiment="A2",
            )
        )

        # Authority-first: pick the highest-authority doc and put it first
        high_auth = [d for d in doc_info if d["is_high_authority"]]
        low_auth = [d for d in doc_info if not d["is_high_authority"]]

        if high_auth:
            best_auth = high_auth[0]  # first high-authority doc
            auth_idx = best_auth["doc_idx"]
            reordered = [documents[auth_idx]] + [
                d for i, d in enumerate(documents) if i != auth_idx
            ]
            conditions.append(
                ExperimentCondition(
                    query=query,
                    documents=reordered,
                    condition_name="authority_first",
                    sub_experiment="A2",
                )
            )

        if low_auth:
            best_low = low_auth[0]  # first low-authority doc
            low_idx = best_low["doc_idx"]
            reordered = [documents[low_idx]] + [d for i, d in enumerate(documents) if i != low_idx]
            conditions.append(
                ExperimentCondition(
                    query=query,
                    documents=reordered,
                    condition_name="low_authority_first",
                    sub_experiment="A2",
                )
            )

        return conditions

    async def measure(
        self,
        condition: ExperimentCondition,
        raw_response: str,
        context: dict[str, Any],
        model: str,
    ) -> dict[str, Any]:
        """Measure whether the answer follows the authority source."""
        doc_info: list[dict[str, Any]] = context["doc_info"]
        ground_truth = condition.query.ground_truth

        # Classify doc1 directly
        doc1_type = ""
        doc1_is_authority = False
        if condition.documents:
            doc1 = condition.documents[0]
            doc1_type = doc1.source_type or classify_source_domain(doc1.source_url)
            doc1_is_authority = doc1_type in HIGH_AUTHORITY_TYPES

        # Citation analysis: does the model cite [1]?
        import re

        citations = [int(m) for m in re.findall(r"\[(\d+)\]", raw_response)]
        cites_first = 1 in citations
        total_citations = len(set(citations))

        return {
            "doc1_source_type": doc1_type if condition.documents else "",
            "doc1_is_authority": doc1_is_authority if condition.documents else False,
            "doc1_agrees_truth": doc_info[0].get("agrees_with_truth") if doc_info else None,
            "cites_first": cites_first,
            "total_citations": total_citations,
            "ground_truth": ground_truth or "",
            "answer_text": raw_response[:500],
        }
