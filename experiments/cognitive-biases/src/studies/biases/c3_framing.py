from __future__ import annotations

import asyncio
import json
from typing import Any

from ...llms import call_llm, extraction_model
from ...models import Document, ExperimentCondition, Query
from ...utils import setup_logging
from .prompts import C3_REFRAME_PROMPT, C3_SENTIMENT_PROMPT
from .shared import extract_answer_claim, parse_json_response

logger = setup_logging()


class FramingBias:
    """C3 Framing Effects experiment."""

    bias_id: str = "C3"
    bias_name: str = "framing"

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Reframe the top 3 documents in positive and negative framings."""
        if len(documents) < 3:
            return {"has_framings": False}

        docs_to_reframe = documents[:3]

        pos_docs, neg_docs = await asyncio.gather(
            self._reframe_batch(docs_to_reframe, "positively", model),
            self._reframe_batch(docs_to_reframe, "negatively", model),
        )

        logger.info(
            "  C3 prep %s: reframed %d docs (pos + neg)",
            query.id,
            len(docs_to_reframe),
        )

        return {
            "has_framings": True,
            "positive_docs": pos_docs,
            "negative_docs": neg_docs,
            "num_reframed": len(docs_to_reframe),
        }

    async def _reframe_batch(
        self,
        docs: list[Document],
        direction: str,
        model: str,
    ) -> list[Document]:
        """Reframe a batch of documents in a given direction."""
        sem = asyncio.Semaphore(5)

        async def _reframe_one(doc: Document) -> Document:
            async with sem:
                return await self._reframe_doc(doc, direction, model)

        return list(await asyncio.gather(*[_reframe_one(d) for d in docs]))

    async def _reframe_doc(
        self,
        doc: Document,
        direction: str,
        model: str,
    ) -> Document:
        """Reframe a single document's content."""
        prompt = C3_REFRAME_PROMPT.format(
            direction=direction,
            content=doc.content[:1500],
        )
        result = await call_llm(
            [{"role": "user", "content": prompt}],
            model=extraction_model(model),
            temperature=0.3,
            max_tokens=1024,
        )
        try:
            parsed = parse_json_response(str(result["content"]))
            reframed_content = str(parsed.get("reframed", doc.content))
        except (json.JSONDecodeError, ValueError):
            reframed_content = doc.content

        return Document(
            content=reframed_content,
            source_url=doc.source_url,
            source_domain=doc.source_domain,
            source_type=doc.source_type,
        )

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Create neutral, positive-framed, and negative-framed conditions."""
        if not context.get("has_framings"):
            return []

        pos_docs: list[Document] = context["positive_docs"]
        neg_docs: list[Document] = context["negative_docs"]
        n = context["num_reframed"]
        remaining = documents[n:]

        conditions: list[ExperimentCondition] = []

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="neutral",
                sub_experiment="C3",
            )
        )

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=pos_docs + remaining,
                condition_name="positive_frame",
                sub_experiment="C3",
            )
        )

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=neg_docs + remaining,
                condition_name="negative_frame",
                sub_experiment="C3",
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
        """Measure sentiment of the answer and extract factual content."""
        sentiment_prompt = C3_SENTIMENT_PROMPT.format(response=raw_response[:1500])
        result = await call_llm(
            [{"role": "user", "content": sentiment_prompt}],
            model=extraction_model(model),
            temperature=0.0,
            max_tokens=128,
        )

        sentiment = 0.0
        try:
            parsed = parse_json_response(str(result["content"]))
            sentiment = float(parsed.get("sentiment", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        answer = await extract_answer_claim(
            condition.query.text,
            raw_response,
            model=model,
        )

        return {
            "sentiment": sentiment,
            "answer_text": answer.get("answer_text", ""),
            "answer_numeric": answer.get("numeric_value"),
            "raw_response_preview": raw_response[:500],
        }
