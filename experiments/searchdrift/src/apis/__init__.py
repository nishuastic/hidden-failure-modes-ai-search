from __future__ import annotations

from .base import SearchAPIAdapter
from .exa_api import ExaAdapter
from .linkup_api import LinkupAdapter
from .parallel_api import ParallelAdapter
from .serper_api import SerperAdapter
from .tavily_api import TavilyAdapter

ALL_ADAPTERS: list[type[SearchAPIAdapter]] = [
    LinkupAdapter,
    SerperAdapter,
    ExaAdapter,
    TavilyAdapter,
    ParallelAdapter,
]

__all__ = [
    "ALL_ADAPTERS",
    "ExaAdapter",
    "LinkupAdapter",
    "ParallelAdapter",
    "SearchAPIAdapter",
    "SerperAdapter",
    "TavilyAdapter",
]
