from __future__ import annotations

import json
from collections import defaultdict
from typing import Any
from urllib.parse import urlparse

from . import DATA_DIR, EXPERIMENTS_DIR

H1_TRACES = DATA_DIR / "h1_traces.jsonl"
DOMAIN_CACHE = EXPERIMENTS_DIR / "cognitive-biases" / "data" / "domain_classifications.json"


def _strip_www(netloc: str) -> str:
    return netloc[4:] if netloc.startswith("www.") else netloc


def load_h1_traces() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with H1_TRACES.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_domain_cache() -> dict[str, dict[str, Any]]:
    if DOMAIN_CACHE.exists():
        result: dict[str, dict[str, Any]] = json.loads(DOMAIN_CACHE.read_text())
        return result
    return {}


def reclassify(
    rows: list[dict[str, Any]], domain_cache: dict[str, dict[str, Any]]
) -> dict[str, dict[str, int]]:
    """Return per-category counts: {category: {n, faithful, distorted}}."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "faithful": 0, "distorted": 0})

    for row in rows:
        if row.get("fetch_failed"):
            continue
        url = row.get("url", "")
        try:
            domain = _strip_www(urlparse(url).netloc.lower())
        except Exception:
            domain = ""

        entry = domain_cache.get(domain)
        category = entry["category"] if entry else "other"

        h1 = row.get("h1_distortion", "")
        counts[category]["n"] += 1
        if h1 == "faithful":
            counts[category]["faithful"] += 1
        else:
            counts[category]["distorted"] += 1

    return dict(counts)


def print_table(counts: dict[str, dict[str, int]]) -> None:
    order = ["high_authority", "low_authority", "other"]
    print(f"{'Source type':<20} {'n':>6} {'Faithful':>10} {'Distorted':>10}")
    print("-" * 50)
    for cat in order:
        d = counts.get(cat, {"n": 0, "faithful": 0, "distorted": 0})
        n = d["n"]
        f_pct = d["faithful"] / n * 100.0 if n > 0 else 0.0
        dist_pct = d["distorted"] / n * 100.0 if n > 0 else 0.0
        print(f"{cat:<20} {n:>6} {f_pct:>9.1f}% {dist_pct:>9.1f}%")


def main() -> None:
    rows = load_h1_traces()
    domain_cache = load_domain_cache()

    classified = [r for r in rows if not r.get("fetch_failed")]
    print(f"Total h1_traces rows: {len(rows)}")
    print(f"Successfully fetched: {len(classified)}")
    print(f"Domain cache entries: {len(domain_cache)}\n")

    counts = reclassify(rows, domain_cache)
    print("H1 Distortion by Domain Category (LLM-classified)")
    print_table(counts)

    order = ["high_authority", "low_authority", "other"]
    print("\n% LaTeX table rows:")
    for cat in order:
        d = counts.get(cat, {"n": 0, "faithful": 0, "distorted": 0})
        n = d["n"]
        f_pct = d["faithful"] / n * 100.0 if n > 0 else 0.0
        dist_pct = d["distorted"] / n * 100.0 if n > 0 else 0.0
        label = cat.replace("_", "\\_")
        print(f"{label} & {n} & {f_pct:.1f}\\% & {dist_pct:.1f}\\% \\\\")


if __name__ == "__main__":
    main()
