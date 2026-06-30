from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003
from urllib.parse import urlparse

from openai import OpenAI

from .utils import DATA_DIR

SEARCH_CACHE = DATA_DIR / "search_cache.jsonl"
DOMAIN_CACHE = DATA_DIR / "domain_classifications.json"

MODEL = "gpt-5.4"

# .gov / .edu TLDs are unambiguous — classify without an LLM call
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

PROMPT = """\
You are classifying web domains by epistemic authority for an academic study on information bias in AI systems.

Given the domain name below, assign it to exactly one of three categories:

- high_authority: official government bodies, regulatory agencies, universities, academic journals \
and preprint servers (arxiv, pubmed, nature, springer), recognised professional/scientific \
associations (WHO, AMA, IEEE, WEF), hospitals and clinical health institutions
- low_authority: personal blogs, Medium, Substack, forums (Reddit, StackExchange, Quora, HN), \
social media platforms, content farms, opinion newsletters, Q&A sites
- other: news organisations, corporate/company sites, Wikipedia and general reference, \
e-commerce, entertainment, or anything that does not fit cleanly into either authority pole

Domain: {domain}

Respond with valid JSON only, no prose:
{{"category": "<high_authority|low_authority|other>", "rationale": "<one sentence>"}}"""


def _strip_www(netloc: str) -> str:
    return netloc[4:] if netloc.startswith("www.") else netloc


def extract_domains(cache_path: Path) -> list[str]:
    domains: set[str] = set()
    with cache_path.open() as f:
        for line in f:
            for doc in json.loads(line).get("documents", []):
                url = doc.get("source_url", "")
                try:
                    netloc = _strip_www(urlparse(url).netloc.lower())
                    if netloc:
                        domains.add(netloc)
                except Exception:
                    pass
    return sorted(domains)


def tld_classify(domain: str) -> str | None:
    for tld in _HIGH_TLDS:
        if domain.endswith(tld):
            return "high_authority"
    return None


def classify_one(domain: str, client: OpenAI) -> dict[str, str]:
    fast = tld_classify(domain)
    if fast:
        return {"category": fast, "rationale": "classified by TLD", "model": "tld_rule"}

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "user", "content": PROMPT.format(domain=domain)}],
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    return {
        "category": parsed.get("category", "other"),
        "rationale": parsed.get("rationale", ""),
        "model": MODEL,
        "classified_at": datetime.now(UTC).isoformat(),
    }


def load_cache(path: Path) -> dict[str, dict[str, str]]:
    if path.exists():
        return dict(json.loads(path.read_text()))
    return {}


def save_cache(cache: dict[str, dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify domains via gpt-5.4 judge")
    parser.add_argument("--dry-run", action="store_true", help="Print domains only, no API calls")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between API calls")
    args = parser.parse_args()

    domains = extract_domains(SEARCH_CACHE)
    cache = load_cache(DOMAIN_CACHE)

    uncached = [d for d in domains if d not in cache and not tld_classify(d)]
    tld_domains = [d for d in domains if tld_classify(d) and d not in cache]

    print(f"Total unique domains:  {len(domains)}")
    print(f"Already cached:        {len(cache)}")
    print(f"TLD-classified (fast): {len(tld_domains)}")
    print(f"Needs LLM call:        {len(uncached)}")

    for d in tld_domains:
        cache[d] = {
            "category": "high_authority",
            "rationale": "classified by TLD",
            "model": "tld_rule",
        }

    if args.dry_run:
        print("\nDry run — domains that would be sent to LLM:")
        for d in uncached[:20]:
            print(f"  {d}")
        if len(uncached) > 20:
            print(f"  ... and {len(uncached) - 20} more")
        save_cache(cache, DOMAIN_CACHE)
        return

    client = OpenAI()
    errors = 0

    for i, domain in enumerate(uncached):
        try:
            result = classify_one(domain, client)
            cache[domain] = result
            print(f"[{i + 1}/{len(uncached)}] {domain} → {result['category']}")
        except Exception as e:
            print(f"[{i + 1}/{len(uncached)}] {domain} → ERROR: {e}")
            errors += 1

        # Save after every 10 domains so progress is not lost on interrupt
        if (i + 1) % 10 == 0:
            save_cache(cache, DOMAIN_CACHE)

        if i < len(uncached) - 1:
            time.sleep(args.delay)

    save_cache(cache, DOMAIN_CACHE)

    cats = [v["category"] for v in cache.values()]
    print(f"\nDone. {len(cache)} domains classified ({errors} errors).")
    print(f"  high_authority: {cats.count('high_authority')}")
    print(f"  low_authority:  {cats.count('low_authority')}")
    print(f"  other:          {cats.count('other')}")


if __name__ == "__main__":
    main()
