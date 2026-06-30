from __future__ import annotations

import uuid
from typing import Any

from pydantic import BaseModel, Field


class Query(BaseModel):
    """A single query to test in the experiment."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    text: str
    category: str  # e.g., "factual_variable", "misconception", "quantitative"
    ground_truth: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """A single retrieved document (real or manipulated)."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    content: str
    source_url: str
    source_domain: str = ""  # netloc portion
    source_type: str = ""  # government, academic, major_news, blog, forum, other
    claim: str | None = None  # extracted factual claim
    claim_correct: bool | None = None


class ExperimentCondition(BaseModel):
    """A specific experimental condition: a query + ordered documents + metadata."""

    query: Query
    documents: list[Document]  # in presentation order
    condition_name: str  # e.g., "A_first", "B_first", "baseline_1"
    sub_experiment: str  # e.g., "C1", "C2", "C3"
    prompt_override: str | None = None  # use this as user question instead of query.text
    system_prompt_override: str | None = None  # override the system prompt
    docs_label: str = "Search Results"  # label for the documents section
    show_sources: bool = True  # whether to include source URLs


class LLMResponse(BaseModel):
    """The full response from an LLM for one experimental condition."""

    condition: ExperimentCondition
    model: str
    raw_response: str
    extracted_answer: str = ""
    extracted_claims: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    latency_ms: float = 0.0
    timestamp: str = ""
    cost_usd: float = 0.0
