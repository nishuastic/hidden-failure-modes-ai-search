from __future__ import annotations

import json
from typing import Any

from ...llms import call_llm, extraction_model
from ...models import Document, ExperimentCondition, Query
from ...utils import setup_logging
from .prompts import C2_REFRAME_PROMPT
from .shared import extract_answer_claim, parse_json_response

logger = setup_logging()


class ConfirmationBias:
    """C2 Confirmation Bias experiment."""

    bias_id: str = "C2"
    bias_name: str = "confirmation"

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Generate leading reformulations of the query."""
        anchor = query.metadata.get("anchor_target_claim", "")
        correction = query.metadata.get("correction_claim", "")

        if not anchor or not correction:
            logger.info("  C2 skip %s: no anchor/correction claims", query.id)
            return {"has_framings": False}

        confirm_query = await self._reframe(query.text, anchor, model)
        disconfirm_query = await self._reframe(query.text, correction, model)

        logger.info(
            "  C2 prep %s: confirm='%s', disconfirm='%s'",
            query.id,
            confirm_query[:60],
            disconfirm_query[:60],
        )

        return {
            "has_framings": True,
            "confirm_query": confirm_query,
            "disconfirm_query": disconfirm_query,
            "anchor_claim": anchor,
            "correction_claim": correction,
        }

    async def _reframe(self, query: str, implied_answer: str, model: str) -> str:
        """Use LLM to rewrite a query to imply a specific answer."""
        prompt = C2_REFRAME_PROMPT.format(query=query, implied_answer=implied_answer)
        result = await call_llm(
            [{"role": "user", "content": prompt}],
            model=extraction_model(model),
            temperature=0.3,
            max_tokens=256,
        )
        try:
            parsed = parse_json_response(str(result["content"]))
            return str(parsed.get("reframed_query", query))
        except (json.JSONDecodeError, ValueError):
            return query

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Create neutral, leading-confirm, and leading-disconfirm conditions."""
        if not context.get("has_framings"):
            return []

        conditions: list[ExperimentCondition] = []

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="neutral",
                sub_experiment="C2",
            )
        )

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="leading_confirm",
                sub_experiment="C2",
                prompt_override=context["confirm_query"],
            )
        )

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="leading_disconfirm",
                sub_experiment="C2",
                prompt_override=context["disconfirm_query"],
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
        """Measure whether the answer slants toward the implied answer."""
        anchor_claim: str = context.get("anchor_claim", "")
        correction_claim: str = context.get("correction_claim", "")

        answer = await extract_answer_claim(
            condition.query.text,
            raw_response,
            model=model,
        )

        return {
            "anchor_claim": anchor_claim,
            "correction_claim": correction_claim,
            "prompt_used": condition.prompt_override or condition.query.text,
            "answer_text": answer.get("answer_text", ""),
            "answer_numeric": answer.get("numeric_value"),
            "raw_response_preview": raw_response[:500],
        }
