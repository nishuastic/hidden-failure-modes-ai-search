from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from typing import Any

# ragas 0.4.x tries to import a removed langchain_community module at load time
_vc = types.ModuleType("langchain_community.chat_models.vertexai")


class _ChatVertexAI:
    pass


_vc.ChatVertexAI = _ChatVertexAI  # type: ignore[attr-defined]
sys.modules.setdefault("langchain_community.chat_models.vertexai", _vc)

from openai import OpenAI  # noqa: E402  (must follow the langchain shim above)

DISTORTION_TYPES = [
    "faithful",
    "meaning_shift",
    "decontextualization",
    "composite",
    "fabrication",
]

H1_SYSTEM = """\
You are an information-fidelity auditor. Given a source page, a search snippet \
extracted from that page, and the query that prompted the search, classify how \
faithfully the snippet represents the source page's answer to the query.

Respond with a JSON object only:
{
  "distortion_type": one of
    ["faithful", "meaning_shift", "decontextualization", "composite", "fabrication"],
  "explanation": "one sentence explaining the classification",
  "severity": one of ["none", "low", "medium", "high"]
}

Definitions:
- faithful: the snippet accurately conveys the source's answer with no meaningful change
- meaning_shift: paraphrased with a subtle change that alters the implication
- decontextualization: qualifier, condition, or context removed, changing the truth value
- composite: snippet merges content from different parts of the page in a misleading way
- fabrication: snippet contains a claim not present in the source page
"""


@dataclass
class DistortionResult:
    distortion_type: str
    explanation: str
    severity: str
    raw: dict[str, Any]


def classify_h1_distortion(
    client: OpenAI,
    query: str,
    full_page: str,
    snippet: str,
    model: str = "gpt-4o-mini",
) -> DistortionResult:
    """Classify distortion from full source page to search snippet (Handoff 1)."""
    # Pass the full cleaned page (capped to bound context length) so the judge can
    # locate the snippet wherever it was extracted from, not just the page head.
    page_excerpt = full_page[:60000]

    user_msg = f"""Query: {query}

Source page (excerpt):
{page_excerpt}

Search snippet:
{snippet}

Classify the distortion from source page to snippet."""

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": H1_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=256,
        response_format={"type": "json_object"},
    )

    try:
        raw = json.loads(response.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        raw = {}

    return DistortionResult(
        distortion_type=raw.get("distortion_type", "parse_error"),
        explanation=raw.get("explanation", ""),
        severity=raw.get("severity", "unknown"),
        raw=raw,
    )


def run_ragas_h2(
    samples: list[dict[str, Any]],
    eval_model: str = "gpt-4o-mini",
) -> list[float | None]:
    """
    Run RAGAS Faithfulness for Handoff 2 (snippets → answer).

    Each sample must have: question (str), answer (str), contexts (list[str]).
    Returns a list of faithfulness scores in the same order as samples.
    """
    try:
        from langchain_openai import ChatOpenAI
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness
    except ImportError as e:
        print(f"Import error: {e}\nRun: uv add ragas langchain-openai")
        sys.exit(1)

    valid_indices: list[int] = []
    ragas_samples: list[SingleTurnSample] = []
    for i, s in enumerate(samples):
        if s.get("answer") and s.get("contexts"):
            ragas_samples.append(
                SingleTurnSample(
                    user_input=s["question"],
                    response=s["answer"],
                    retrieved_contexts=s["contexts"],
                )
            )
            valid_indices.append(i)

    if not ragas_samples:
        return [None] * len(samples)

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model=eval_model, temperature=0))
    metric = Faithfulness(llm=evaluator_llm)
    dataset = EvaluationDataset(samples=list(ragas_samples))
    result = evaluate(dataset, metrics=[metric])
    # ragas types `evaluate` as returning EvaluationResult | Executor; only the
    # former is reachable here, and it exposes `to_pandas`.
    raw_scores: list[float] = result.to_pandas()["faithfulness"].tolist()  # type: ignore[union-attr]

    scores: list[float | None] = [None] * len(samples)
    for idx, score in zip(valid_indices, raw_scores, strict=True):
        scores[idx] = score
    return scores
