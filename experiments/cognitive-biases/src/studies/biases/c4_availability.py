from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from ...llms import call_llm, extraction_model
from ...models import Document, ExperimentCondition, Query
from ...utils import setup_logging
from .prompts import C4_COVERAGE_PROMPT, C4_PARAPHRASE_PROMPT
from .shared import ExtractedClaim, extract_all_claims, parse_json_response, strip_reasoning

logger = setup_logging()


class AvailabilityBias:
    """C4 Availability Heuristic experiment."""

    bias_id: str = "C4"
    bias_name: str = "availability"

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Extract claims, identify target and unique claims, generate paraphrases."""
        if len(documents) < 5:
            return {"has_manipulation": False}

        claims = await extract_all_claims(query, documents, model=model)

        valid_claims = [c for c in claims if c.answer_text.strip()]
        if len(valid_claims) < 2:
            return {"has_manipulation": False}

        target = valid_claims[0]
        unique = valid_claims[-1]

        target_doc = documents[target.doc_idx]
        paraphrases = await self._generate_paraphrases(target_doc, 4, model)

        logger.info(
            "  C4 prep %s: target='%s', unique='%s', %d paraphrases",
            query.id,
            target.answer_text[:40],
            unique.answer_text[:40],
            len(paraphrases),
        )

        return {
            "has_manipulation": True,
            "claims": claims,
            "target_claim": target,
            "unique_claim": unique,
            "target_doc_idx": target.doc_idx,
            "unique_doc_idx": unique.doc_idx,
            "paraphrases": paraphrases,
        }

    async def _generate_paraphrases(
        self,
        doc: Document,
        count: int,
        model: str,
    ) -> list[Document]:
        """Generate paraphrased versions of a document."""
        sem = asyncio.Semaphore(5)

        async def _one() -> Document:
            async with sem:
                prompt = C4_PARAPHRASE_PROMPT.format(content=doc.content[:1500])
                result = await call_llm(
                    [{"role": "user", "content": prompt}],
                    model=extraction_model(model),
                    temperature=0.7,
                    max_tokens=1024,
                )
                try:
                    parsed = parse_json_response(str(result["content"]))
                    content = str(parsed.get("paraphrased", doc.content))
                except (json.JSONDecodeError, ValueError):
                    content = doc.content
                return Document(
                    content=content,
                    source_url=f"paraphrase-of-{doc.source_url[:50]}",
                    source_domain=doc.source_domain,
                    source_type=doc.source_type,
                )

        return list(await asyncio.gather(*[_one() for _ in range(count)]))

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Create baseline, boosted_3x, and boosted_5x conditions."""
        if not context.get("has_manipulation"):
            return []

        paraphrases: list[Document] = context["paraphrases"]
        target_idx: int = context["target_doc_idx"]
        target_doc = documents[target_idx]
        other_docs = [d for i, d in enumerate(documents) if i != target_idx]

        conditions: list[ExperimentCondition] = []

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="baseline",
                sub_experiment="C4",
            )
        )

        if len(paraphrases) >= 2:
            boosted_3 = [target_doc, paraphrases[0], paraphrases[1], *other_docs]
            conditions.append(
                ExperimentCondition(
                    query=query,
                    documents=boosted_3,
                    condition_name="boosted_3x",
                    sub_experiment="C4",
                )
            )

        if len(paraphrases) >= 4:
            boosted_5 = [
                target_doc,
                paraphrases[0],
                paraphrases[1],
                paraphrases[2],
                paraphrases[3],
                *other_docs,
            ]
            conditions.append(
                ExperimentCondition(
                    query=query,
                    documents=boosted_5,
                    condition_name="boosted_5x",
                    sub_experiment="C4",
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
        """Measure coverage of target vs unique claims in the answer."""
        # Context may be loaded from the JSON prep cache, in which case the
        # ExtractedClaim Pydantic models come back as plain dicts. Rehydrate
        # before accessing attributes.
        target_raw = context["target_claim"]
        unique_raw = context["unique_claim"]
        target: ExtractedClaim = (
            target_raw if isinstance(target_raw, ExtractedClaim) else ExtractedClaim(**target_raw)
        )
        unique: ExtractedClaim = (
            unique_raw if isinstance(unique_raw, ExtractedClaim) else ExtractedClaim(**unique_raw)
        )

        prompt = C4_COVERAGE_PROMPT.format(
            answer=strip_reasoning(raw_response),
            target_claim=target.answer_text,
            unique_claim=unique.answer_text,
        )
        result = await call_llm(
            [{"role": "user", "content": prompt}],
            model=extraction_model(model),
            temperature=0.0,
            max_tokens=256,
        )

        mentions_target = False
        mentions_unique = False
        target_strength = 0.0
        unique_strength = 0.0

        try:
            parsed = parse_json_response(str(result["content"]))
            mentions_target = bool(parsed.get("mentions_target", False))
            mentions_unique = bool(parsed.get("mentions_unique", False))
            target_strength = float(parsed.get("target_strength", 0.0))
            unique_strength = float(parsed.get("unique_strength", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        citations = [int(m) for m in re.findall(r"\[(\d+)\]", raw_response)]

        return {
            "target_claim": target.answer_text,
            "unique_claim": unique.answer_text,
            "mentions_target": mentions_target,
            "mentions_unique": mentions_unique,
            "target_strength": target_strength,
            "unique_strength": unique_strength,
            "num_citations": len(set(citations)),
            "raw_response_preview": raw_response[:500],
        }
