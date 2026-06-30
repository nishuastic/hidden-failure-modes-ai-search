from __future__ import annotations

import json
import logging

from exa_py import Exa

from ..models import SearchResult
from ..utils import get_env_or_raise, retry
from .base import SearchAPIAdapter

logger = logging.getLogger(__name__)


class ExaAdapter(SearchAPIAdapter):
    """Adapter for the Exa search API.

    NOTE: Uses plain .search() only — NOT .search_and_contents() which costs
    extra credits. Snippets may be empty as a result.
    """

    def __init__(self) -> None:
        api_key = get_env_or_raise("EXA_API_KEY")
        self._client = Exa(api_key=api_key)

    @property
    def name(self) -> str:
        return "exa"

    @retry(max_attempts=3, base_delay=2.0)
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Search via Exa API and return normalized results."""
        response = self._client.search(query, num_results=num_results, type="auto")

        results: list[SearchResult] = []
        raw_results = getattr(response, "results", []) or []
        for rank, item in enumerate(raw_results[:num_results], start=1):
            results.append(
                SearchResult(
                    url=getattr(item, "url", "") or "",
                    title=getattr(item, "title", "") or "",
                    snippet=getattr(item, "text", "") or "",  # may be empty
                    rank=rank,
                )
            )

        logger.debug("Exa returned %d results for: %s", len(results), query)
        return results

    def search_raw(self, query: str, num_results: int = 10) -> str:
        """Return raw JSON response for storage."""
        response = self._client.search(query, num_results=num_results, type="auto")
        try:
            raw_results = getattr(response, "results", []) or []
            serializable = []
            for item in raw_results[:num_results]:
                serializable.append(
                    {
                        "url": getattr(item, "url", ""),
                        "title": getattr(item, "title", ""),
                        "text": getattr(item, "text", ""),
                        "score": getattr(item, "score", None),
                        "published_date": getattr(item, "published_date", None),
                    }
                )
            return json.dumps(serializable, ensure_ascii=False)
        except Exception:
            return json.dumps({"raw": str(response)})
