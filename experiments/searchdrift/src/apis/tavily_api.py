from __future__ import annotations

import json
import logging

from tavily import TavilyClient

from ..models import SearchResult
from ..utils import get_env_or_raise, retry
from .base import SearchAPIAdapter

logger = logging.getLogger(__name__)


class TavilyAdapter(SearchAPIAdapter):
    """Adapter for the Tavily search API."""

    def __init__(self) -> None:
        api_key = get_env_or_raise("TAVILY_API_KEY")
        self._client = TavilyClient(api_key=api_key)

    @property
    def name(self) -> str:
        return "tavily"

    @retry(max_attempts=3, base_delay=2.0)
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Search via Tavily API and return normalized results."""
        response = self._client.search(query, max_results=num_results)

        results: list[SearchResult] = []
        raw_results = response.get("results", [])
        for rank, item in enumerate(raw_results[:num_results], start=1):
            results.append(
                SearchResult(
                    url=item.get("url", ""),
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),  # Tavily uses "content" for snippet
                    rank=rank,
                )
            )

        logger.debug("Tavily returned %d results for: %s", len(results), query)
        return results

    def search_raw(self, query: str, num_results: int = 10) -> str:
        """Return raw JSON response for storage."""
        response = self._client.search(query, max_results=num_results)
        return json.dumps(response, ensure_ascii=False, default=str)
