from __future__ import annotations

import logging

import httpx

from ..models import SearchResult
from ..utils import get_env_or_raise, retry
from .base import SearchAPIAdapter

logger = logging.getLogger(__name__)

PARALLEL_URL = "https://api.parallel.ai/v1beta/search"


class ParallelAdapter(SearchAPIAdapter):
    """Adapter for the Parallel AI search API.

    Docs: https://docs.parallel.ai/search-api/search-quickstart
    """

    def __init__(self) -> None:
        self._api_key = get_env_or_raise("PARALLEL_API_KEY")

    @property
    def name(self) -> str:
        return "parallel"

    @retry(max_attempts=3, base_delay=2.0)
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Search via Parallel AI API and return normalized results."""
        headers = {
            "x-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "objective": query,
            "search_queries": [query],
            "mode": "fast",
            "excerpts": {"max_chars_per_result": 500},
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(PARALLEL_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchResult] = []
        raw_results = data.get("results", []) or []
        for rank, item in enumerate(raw_results[:num_results], start=1):
            excerpts = item.get("excerpts", []) or []
            snippet = excerpts[0] if excerpts else ""
            results.append(
                SearchResult(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=snippet,
                    rank=rank,
                )
            )

        logger.debug("Parallel returned %d results for: %s", len(results), query)
        return results

    def search_raw(self, query: str, num_results: int = 10) -> str:
        """Return raw JSON response for storage."""
        headers = {
            "x-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "objective": query,
            "search_queries": [query],
            "mode": "fast",
            "excerpts": {"max_chars_per_result": 500},
        }

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(PARALLEL_URL, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.text
