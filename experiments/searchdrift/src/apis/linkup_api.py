from __future__ import annotations

import json
import logging

from linkup import LinkupClient

from ..models import SearchResult
from ..utils import get_env_or_raise, retry
from .base import SearchAPIAdapter

logger = logging.getLogger(__name__)


class LinkupAdapter(SearchAPIAdapter):
    """Adapter for the Linkup search API."""

    def __init__(self) -> None:
        api_key = get_env_or_raise("LINKUP_API_KEY")
        self._client = LinkupClient(api_key=api_key)

    @property
    def name(self) -> str:
        return "linkup"

    @retry(max_attempts=3, base_delay=2.0)
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Search via Linkup API and return normalized results."""
        response = self._client.search(
            query=query,
            depth="standard",
            output_type="searchResults",
        )

        results: list[SearchResult] = []
        # response.results is a list of search result objects
        raw_results = getattr(response, "results", []) or []
        for rank, item in enumerate(raw_results[:num_results], start=1):
            results.append(
                SearchResult(
                    url=getattr(item, "url", "") or "",
                    title=getattr(item, "name", "") or "",
                    snippet=getattr(item, "content", "") or "",
                    rank=rank,
                )
            )

        logger.debug("Linkup returned %d results for: %s", len(results), query)
        return results

    def search_raw(self, query: str, num_results: int = 10) -> str:
        """Return raw JSON response for storage."""
        response = self._client.search(
            query=query,
            depth="standard",
            output_type="searchResults",
        )
        # Serialize whatever we can
        try:
            raw_results = getattr(response, "results", []) or []
            serializable = []
            for item in raw_results[:num_results]:
                serializable.append(
                    {
                        "url": getattr(item, "url", ""),
                        "name": getattr(item, "name", ""),
                        "content": getattr(item, "content", ""),
                    }
                )
            return json.dumps(serializable, ensure_ascii=False)
        except Exception:
            return json.dumps({"raw": str(response)})
