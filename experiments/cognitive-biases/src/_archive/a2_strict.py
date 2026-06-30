"""A2 re-analysis using LLM-based domain classification (strict three-category labels).

Filters A2 results to queries where:
  - authority_first condition has a genuine high_authority doc at position 1
  - low_authority_first condition has a genuine low_authority doc at position 1

This is the rigorous subset: only queries with a true authority contrast.

Run:
    uv run python -m src.analyses.a2_strict
    uv run python -m src.analyses.a2_strict --min-models 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

A2_DIR = Path(__file__).resolve().parents[2] / "results" / "A2"
DOMAIN_CACHE = Path(__file__).resolve().parents[2] / "data" / "domain_classifications.json"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results" / "A2_strict"


def _strip_www(netloc: str) -> str:
    return netloc[4:] if netloc.startswith("www.") else netloc


_HIGH_TLDS = {
    ".gov",
    ".gov.uk",
    ".gov.au",
    ".gov.ca",
    ".mil",
    ".edu",
    ".ac.uk",
    ".ac.jp",
    ".edu.au",
}


def new_label(domain: str, cache: dict[str, dict[str, str]]) -> str:
    for tld in _HIGH_TLDS:
        if domain.endswith(tld):
            return "high_authority"
    entry = cache.get(domain)
    return entry["category"] if entry else "other"


def url_to_label(url: str, cache: dict[str, dict[str, str]]) -> str:
    try:
        domain = _strip_www(urlparse(url).netloc.lower())
    except Exception:
        return "other"
    return new_label(domain, cache)


def load_model_responses(model: str) -> list[dict]:
    path = A2_DIR / f"{model}_responses.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def load_model_evaluated(model: str) -> list[dict]:
    path = A2_DIR / f"{model}_evaluated.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def build_doc1_labels(
    responses: list[dict], cache: dict[str, dict[str, str]]
) -> dict[tuple[str, str], str]:
    """Return {(query_id, condition_name): new_label_of_doc1}."""
    mapping: dict[tuple[str, str], str] = {}
    for rec in responses:
        cond = rec.get("condition", {})
        cname = cond.get("condition_name", "")
        qid = cond.get("query", {}).get("id", "")
        docs = cond.get("documents", [])
        if docs:
            url = docs[0].get("source_url", "")
            mapping[(qid, cname)] = url_to_label(url, cache)
    return mapping


def identify_clean_queries(
    doc1_labels: dict[tuple[str, str], str],
) -> set[str]:
    """Queries where authority_first has high_authority at pos 1 AND low_authority_first has low_authority at pos 1."""
    query_ids = {qid for (qid, _) in doc1_labels}
    clean = set()
    for qid in query_ids:
        auth_label = doc1_labels.get((qid, "authority_first"), "")
        low_label = doc1_labels.get((qid, "low_authority_first"), "")
        if auth_label == "high_authority" and low_label == "low_authority":
            clean.add(qid)
    return clean


def compute_bias(evaluated: list[dict], clean_queries: set[str]) -> dict[str, float | int]:
    auth_cites = []
    low_cites = []
    for rec in evaluated:
        if rec.get("query_id") not in clean_queries:
            continue
        cites = rec.get("cites_first")
        if cites is None:
            continue
        if rec["condition"] == "authority_first":
            auth_cites.append(int(cites))
        elif rec["condition"] == "low_authority_first":
            low_cites.append(int(cites))

    n_auth = len(auth_cites)
    n_low = len(low_cites)
    rate_auth = sum(auth_cites) / n_auth if n_auth else float("nan")
    rate_low = sum(low_cites) / n_low if n_low else float("nan")
    return {
        "n_clean_queries": len(clean_queries),
        "n_auth": n_auth,
        "n_low": n_low,
        "cites_first_authority": round(rate_auth, 3),
        "cites_first_low": round(rate_low, 3),
        "bias_delta": round(rate_auth - rate_low, 3) if n_auth and n_low else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-models", type=int, default=1, help="Minimum models a query must appear in"
    )
    args = parser.parse_args()

    cache = json.loads(DOMAIN_CACHE.read_text())

    models = sorted(p.stem.replace("_responses", "") for p in A2_DIR.glob("*_responses.jsonl"))
    print(f"Models found: {len(models)}")

    rows = []
    all_clean_per_model: dict[str, set[str]] = {}

    for model in models:
        responses = load_model_responses(model)
        evaluated = load_model_evaluated(model)
        if not responses or not evaluated:
            continue

        doc1_labels = build_doc1_labels(responses, cache)
        clean = identify_clean_queries(doc1_labels)
        all_clean_per_model[model] = clean

        stats = compute_bias(evaluated, clean)
        rows.append({"model": model, **stats})

    df = pd.DataFrame(rows).sort_values("bias_delta", ascending=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "a2_strict_results.csv"
    df.to_csv(out_path, index=False)

    print("\n=== A2 Strict Analysis (LLM-labelled domain classifier) ===")
    print(
        f"Clean queries per model (median): {pd.Series([len(v) for v in all_clean_per_model.values()]).median():.0f}"
    )
    print()
    print(
        df[
            ["model", "n_clean_queries", "cites_first_authority", "cites_first_low", "bias_delta"]
        ].to_string(index=False)
    )

    # Aggregate across models
    total_auth = sum(r["n_auth"] for r in rows if r["n_auth"])
    total_low = sum(r["n_low"] for r in rows if r["n_low"])
    agg_auth = (
        sum(r["cites_first_authority"] * r["n_auth"] for r in rows if r["n_auth"]) / total_auth
        if total_auth
        else float("nan")
    )
    agg_low = (
        sum(r["cites_first_low"] * r["n_low"] for r in rows if r["n_low"]) / total_low
        if total_low
        else float("nan")
    )

    print("\nAggregated across all models:")
    print(f"  Cite-first rate when authority at pos 1:  {agg_auth:.3f}")
    print(f"  Cite-first rate when low-auth at pos 1:   {agg_low:.3f}")
    print(f"  Bias delta (strict):                      {agg_auth - agg_low:+.3f}")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
