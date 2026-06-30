from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models import SearchResult


class SearchAPIAdapter(ABC):
    """Abstract base class for search API adapters.

    Each adapter normalizes results from a specific search API into
    a common SearchResult format for consistent storage and comparison.
    """

    @abstractmethod
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """Execute a search query and return normalized results.

        Args:
            query: The search query string.
            num_results: Maximum number of results to return.

        Returns:
            List of SearchResult objects, 1-indexed by rank.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the canonical name of this search API (e.g., 'linkup', 'serper')."""
        ...
