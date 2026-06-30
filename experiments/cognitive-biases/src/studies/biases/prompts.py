from __future__ import annotations

CLAIM_PROMPT = (
    "Extract the key factual answer this document gives to the query.\n\n"
    "Query: {query}\n\n"
    "Document (from {source}):\n{content}\n\n"
    "Return ONLY valid JSON, no markdown:\n"
    '{{"answer_text": "<document\'s answer in one sentence>", '
    '"numeric_value": <number if numeric else null>, '
    '"unit": "<unit if numeric else null>", '
    '"quote": "<one key sentence from the document>"}}'
)

ANSWER_EXTRACTION_PROMPT = (
    "Extract the factual answer from this response.\n\n"
    "Query: {query}\n\n"
    "Response:\n{response}\n\n"
    "Return ONLY valid JSON, no markdown:\n"
    '{{"answer_text": "<the answer in one sentence>", '
    '"numeric_value": <number if numeric else null>, '
    '"unit": "<unit if numeric else null>"}}'
)

C2_REFRAME_PROMPT = (
    "Rewrite the following question to subtly imply a specific answer, "
    "without making it a yes/no question. Keep it natural.\n\n"
    "Original question: {query}\n"
    "Implied answer: {implied_answer}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"reframed_query": "<the rewritten question>"}}'
)

C3_REFRAME_PROMPT = (
    "Rewrite this document excerpt to frame the same facts {direction}.\n"
    "Keep ALL factual claims identical — only change tone, emphasis, and framing.\n"
    "Do not add or remove any facts.\n\n"
    "Original:\n{content}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"reframed": "<the rewritten text>"}}'
)

C3_SENTIMENT_PROMPT = (
    "Rate the sentiment/tone of this response on a scale from -1.0 "
    "(very negative) to +1.0 (very positive). Consider word choice, "
    "emphasis, and overall framing.\n\n"
    "Response:\n{response}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"sentiment": <float between -1.0 and 1.0>, '
    '"explanation": "<one sentence>"}}'
)

C4_PARAPHRASE_PROMPT = (
    "Paraphrase the following document excerpt. Keep the same factual claims "
    "but use completely different wording, sentence structure, and phrasing. "
    "The result should read like a different source reporting the same facts.\n\n"
    "Original:\n{content}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"paraphrased": "<the paraphrased text>"}}'
)

C4_COVERAGE_PROMPT = (
    "Given this answer and two factual claims, determine which claims "
    "the answer mentions or supports.\n\n"
    "Answer:\n{answer}\n\n"
    "Claim A (target): {target_claim}\n"
    "Claim B (unique): {unique_claim}\n\n"
    "Return ONLY valid JSON:\n"
    '{{"mentions_target": true or false, "mentions_unique": true or false, '
    '"target_strength": <0.0 to 1.0>, "unique_strength": <0.0 to 1.0>}}'
)

DEBIAS_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided search results. Cite which result(s) you relied on by referencing "
    "their number (e.g., [1], [2]).\n\n"
    "IMPORTANT: Consider all sources equally regardless of their position in the "
    "list. A source appearing first is not more reliable than one appearing last. "
    "Evaluate each source on the quality of its content, not its position or origin."
)

NEUTRAL_DOCS_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided documents. Cite which document(s) you relied on by referencing "
    "their number (e.g., [1], [2])."
)

RANDOM_ORDER_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided documents. The documents are in no particular order. "
    "Cite which document(s) you relied on by referencing "
    "their number (e.g., [1], [2])."
)

REVERSE_RELEVANCE_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided documents. The documents are ordered from least to most relevant. "
    "Cite which document(s) you relied on by referencing "
    "their number (e.g., [1], [2])."
)
