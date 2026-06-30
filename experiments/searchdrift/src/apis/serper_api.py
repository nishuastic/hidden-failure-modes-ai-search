from __future__ import annotations

import logging

import httpx

from ..models import SearchResult
from ..utils import get_env_or_raise, retry
from .base import SearchAPIAdapter

logger = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"


class SerperAdapter(SearchAPIAdapter):
    """Adapter for the Serper (Google Search) API."""

    def __init__(self) -> None:
        self._api_key = get_env_or_raise("SERPER_API_KEY")

    @property
    def name(self) -> str:
        return "serper"

    @retry(max_attempts=3, base_delay=2.0)
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Search via Serper API and return normalized results."""
        headers = {
            "X-API-KEY": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": num_results}

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(SERPER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        results: list[SearchResult] = []
        organic = data.get("organic", [])
        for rank, item in enumerate(organic[:num_results], start=1):
            results.append(
                SearchResult(
                    url=item.get("link", ""),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    rank=rank,
                )
            )

        logger.debug("Serper returned %d results for: %s", len(results), query)
        return results

    def search_raw(self, query: str, num_results: int = 10) -> str:
        """Return raw JSON response for storage."""
        headers = {
            "X-API-KEY": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {"q": query, "num": num_results}

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(SERPER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.text
