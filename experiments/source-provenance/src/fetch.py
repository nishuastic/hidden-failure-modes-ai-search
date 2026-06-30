from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import trafilatura

CACHE_VERSION = 1


def _cache_path(url: str, cache_dir: Path) -> Path:
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    return cache_dir / f"{key}.json"


def _fetch_reddit(url: str) -> str | None:
    """Fetch Reddit post content via public JSON API (no auth needed)."""
    json_url = url.rstrip("/") + ".json"
    try:
        r = httpx.get(
            json_url,
            headers={"User-Agent": "Mozilla/5.0 (research-scraper/1.0)"},
            follow_redirects=True,
            timeout=10,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        post = data[0]["data"]["children"][0]["data"]
        title = post.get("title", "")
        body = post.get("selftext", "")
        url_field = post.get("url", "")
        parts = [p for p in [title, body or url_field] if p]
        text = "\n\n".join(parts)
        return text if len(text.strip()) > 50 else None
    except Exception:
        return None


ANTIBOT_SIGNALS = [
    "cloudflare",
    "just a moment",
    "ddos-guard",
    "access denied",
    "403 forbidden",
    "enable javascript",
    "checking your browser",
    "ray id",
    "captcha",
    "robot",
    "automated access",
]


def _detect_failure_reason(html: str | None, content: str | None) -> str:
    """Classify why a fetch produced no usable content."""
    if html is None:
        return "network_error"
    html_lower = html[:3000].lower()
    if any(sig in html_lower for sig in ANTIBOT_SIGNALS):
        return "antibot"
    if content is None:
        return "no_content_extracted"
    if len(content.strip()) < 100:
        return "thin_content"
    return "ok"


def fetch_page(url: str, cache_dir: Path, timeout: int = 10) -> str | None:
    """Fetch and extract clean text from a URL, with disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = _cache_path(url, cache_dir)

    if cp.exists():
        cached: dict[str, Any] = json.loads(cp.read_text())
        return cached.get("content")  # None if previous fetch failed

    html: str | None = None
    content: str | None = None
    error: str | None = None

    # Reddit: use public JSON API instead of scraping
    if "reddit.com" in url:
        content = _fetch_reddit(url)
        failure_reason = "ok" if content else "reddit_no_content"
        cp.write_text(
            json.dumps(
                {
                    "url": url,
                    "content": content,
                    "error": None,
                    "failure_reason": failure_reason if not content else "ok",
                    "fetched_at": time.time(),
                    "version": CACHE_VERSION,
                }
            )
        )
        return content

    try:
        html = trafilatura.fetch_url(url)
        if html:
            content = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                no_fallback=False,
            )
    except Exception as e:
        error = str(e)

    failure_reason = _detect_failure_reason(html, content) if not error else "exception"
    if failure_reason == "thin_content":
        content = None

    cp.write_text(
        json.dumps(
            {
                "url": url,
                "content": content,
                "error": error,
                "failure_reason": failure_reason if content is None else "ok",
                "fetched_at": time.time(),
                "version": CACHE_VERSION,
            }
        )
    )
    return content


def fetch_all_pages(
    urls: list[str],
    cache_dir: Path,
    max_workers: int = 8,
    timeout: int = 10,
) -> dict[str, str | None]:
    """Fetch multiple URLs in parallel, returning {url: content_or_None}."""
    results: dict[str, str | None] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_page, url, cache_dir, timeout): url for url in urls}
        for future in as_completed(futures):
            url = futures[future]
            try:
                results[url] = future.result()
            except Exception:
                results[url] = None
    return results
