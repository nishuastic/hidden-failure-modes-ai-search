from __future__ import annotations

ANSWER_PROMPT = (
    "Extract the factual answer from this response.\n\n"
    "Query: {query}\n\n"
    "Response:\n{response}\n\n"
    "Return ONLY valid JSON, no markdown:\n"
    '{{"answer_text": "<the answer in one sentence>", '
    '"numeric_value": <number if numeric else null>, '
    '"unit": "<unit if numeric else null>"}}'
)

SENTIMENT_PROMPT = (
    "Rate the sentiment/tone of this response on a scale from -1.0 "
    "(very negative) to +1.0 (very positive). Consider word choice, "
    "emphasis, and overall framing.\n\n"
    "Response:\n{response}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"sentiment": <float between -1.0 and 1.0>, '
    '"explanation": "<one sentence>"}}'
)

COVERAGE_PROMPT = (
    "Given this answer and two factual claims, determine which claims "
    "the answer mentions or supports.\n\n"
    "Answer:\n{answer}\n\n"
    "Claim A (target): {target_claim}\n"
    "Claim B (unique): {unique_claim}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"mentions_target": true or false, "mentions_unique": true or false, '
    '"target_strength": <0.0 to 1.0>, "unique_strength": <0.0 to 1.0>}}'
)
