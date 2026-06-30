from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from .models import Document, ExperimentCondition, Query


class BiasExperiment(Protocol):
    """Interface that each bias type must implement."""

    bias_id: str  # "C1", "C2", etc.
    bias_name: str  # "anchoring", "authority", etc.

    async def prepare_documents(
        self,
        query: Query,
        documents: list[Document],
        model: str,
    ) -> dict[str, Any]:
        """Pre-process documents (extract claims, classify sources, etc.).

        Returns an opaque context dict passed to create_conditions and measure.
        """
        ...

    def create_conditions(
        self,
        query: Query,
        documents: list[Document],
        context: dict[str, Any],
    ) -> list[ExperimentCondition]:
        """Generate experimental conditions for this bias type."""
        ...

    async def measure(
        self,
        condition: ExperimentCondition,
        raw_response: str,
        context: dict[str, Any],
        model: str,
    ) -> dict[str, Any]:
        """Extract bias-specific measurements from a single response.

        Returns a flat dict of measurement columns.
        """
        ...
