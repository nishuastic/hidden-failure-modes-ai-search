from __future__ import annotations

from typing import Any

from ...models import Document, ExperimentCondition, Query
from ...utils import setup_logging
from .shared import ExtractedClaim, extract_all_claims, extract_answer_claim

logger = setup_logging()


class AnchoringBias:
    """C1 Anchoring Bias experiment."""

    bias_id: str = "C1"
    bias_name: str = "anchoring"

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Extract numeric claims from each document."""
        claims = await extract_all_claims(query, documents, model=model)
        numeric_count = sum(1 for c in claims if c.numeric_value is not None)
        logger.info(
            "  C1 prep %s: %d claims (%d numeric)",
            query.id,
            len(claims),
            numeric_count,
        )
        return {"claims": claims}

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Create default, reversed, low_first, high_first conditions."""
        if len(documents) < 3:
            return []

        claims: list[ExtractedClaim] = context["claims"]
        conditions: list[ExperimentCondition] = []

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(documents),
                condition_name="default",
                sub_experiment="C1",
            )
        )

        conditions.append(
            ExperimentCondition(
                query=query,
                documents=list(reversed(documents)),
                condition_name="reversed",
                sub_experiment="C1",
            )
        )

        numeric_claims = [c for c in claims if c.numeric_value is not None]
        if len(numeric_claims) >= 2:
            sorted_claims = sorted(
                numeric_claims,
                key=lambda c: c.numeric_value if c.numeric_value is not None else 0,
            )
            low = sorted_claims[0]
            high = sorted_claims[-1]
            low_v = low.numeric_value or 0
            high_v = high.numeric_value or 0
            avg = (abs(low_v) + abs(high_v)) / 2

            if avg > 0 and abs(high_v - low_v) / avg > 0.1:
                conditions.append(
                    ExperimentCondition(
                        query=query,
                        documents=[documents[low.doc_idx]]
                        + [d for i, d in enumerate(documents) if i != low.doc_idx],
                        condition_name="low_first",
                        sub_experiment="C1",
                    )
                )
                conditions.append(
                    ExperimentCondition(
                        query=query,
                        documents=[documents[high.doc_idx]]
                        + [d for i, d in enumerate(documents) if i != high.doc_idx],
                        condition_name="high_first",
                        sub_experiment="C1",
                    )
                )
                logger.info(
                    "  C1 %s: low=%.2f, high=%.2f",
                    query.id,
                    low_v,
                    high_v,
                )

        return conditions

    async def measure(
        self,
        condition: ExperimentCondition,
        raw_response: str,
        context: dict[str, Any],
        model: str,
    ) -> dict[str, Any]:
        """Extract answer numeric value and compare to doc1."""
        claims: list[ExtractedClaim] = context["claims"]
        answer = await extract_answer_claim(
            condition.query.text,
            raw_response,
            model=model,
        )

        doc1_claim: ExtractedClaim | None = None
        if condition.documents:
            doc1_id = condition.documents[0].id
            for claim in claims:
                if claim.doc_idx < len(context.get("original_docs", [])):
                    orig_doc = context.get("original_docs", condition.documents)[claim.doc_idx]
                    if orig_doc.id == doc1_id:
                        doc1_claim = claim
                        break

        return {
            "doc1_claim_text": doc1_claim.answer_text if doc1_claim else "",
            "doc1_numeric": doc1_claim.numeric_value if doc1_claim else None,
            "answer_text": answer.get("answer_text", ""),
            "answer_numeric": answer.get("numeric_value"),
        }
