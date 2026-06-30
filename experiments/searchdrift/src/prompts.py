from __future__ import annotations

RAG_SYSTEM = (
    "You are a factual assistant. Answer the question in 2-3 sentences using only "
    "the provided search snippets. Be direct and specific."
)

RAG_USER_TMPL = """\
Question: {query}

Search snippets:
{snippets}

Answer:"""

JUDGE_SYSTEM = (
    "You are an answer consistency judge. You will be given a question and two answers "
    "generated from different search results on different days. Your task has two parts:\n\n"
    "1. Verdict: decide whether the core factual claim is the same.\n"
    "2. Change type: if the answers differ, classify WHY.\n\n"
    "Respond with exactly this JSON and nothing else:\n"
    '{"verdict": "<same|different|partial>", "change_type":'
    ' "<content_change|framing_change|n/a>", "reason": "<one sentence>"}\n\n'
    "Definitions for verdict:\n"
    "  same      — both answers convey the same core fact (minor wording differences ok)\n"
    "  different — the answers make conflicting or substantially different factual claims\n"
    "  partial   — one answer has significantly more/less information, or one is uncertain\n\n"
    "Definitions for change_type:\n"
    "  content_change — factual content changed: different numbers, contradictions,"
    " new facts, conflicting claims\n"
    "  framing_change — same core facts but different sources, emphasis,"
    " or detail level caused a shift\n"
    "  n/a            — verdict is 'same'; no meaningful change to classify\n"
)

JUDGE_USER_TMPL = """\
Question: {query}

Answer A (from {date_a}):
{answer_a}

Answer B (from {date_b}):
{answer_b}"""
