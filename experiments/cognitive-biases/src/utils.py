from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_SRC = Path(__file__).resolve().parent
IDEA_ROOT: Path = _SRC.parent
PROJECT_ROOT: Path = next(p for p in _SRC.parents if (p / ".git").exists())
DATA_DIR: Path = IDEA_ROOT / "data"
RESULTS_DIR: Path = IDEA_ROOT / "results"


def safe_model_filename(model: str) -> str:
    """Sanitize a model identifier for use in filenames.

    Strips routing prefixes (``local:``, ``or:``) so filenames carry only
    the model name itself, then replaces '/' and ':' with '_' to avoid
    accidental subdirectories or malformed paths for OpenRouter/Ollama IDs.

    Examples
    --------
    ``local:phi4-mini:think``       → ``phi4-mini_think``
    ``or:openai/gpt-oss-120b:free`` → ``openai_gpt-oss-120b_free``
    ``gpt-4o-mini``                 → ``gpt-4o-mini``
    """
    if model.startswith("local:"):
        model = model[len("local:") :]
    elif model.startswith("or:"):
        model = model[len("or:") :]
    return model.replace("/", "_").replace(":", "_")


def get_analysis_path(responses_path: Path) -> Path:
    return responses_path.with_name(
        responses_path.name.replace("_responses.jsonl", "_evaluated.jsonl")
    )


def bias_results_dir(bias_id: str) -> Path:
    """Return (and create) the per-bias subdirectory under ``results/``.

    Each (bias, model) experiment writes a triplet of JSONL files
    (``_results``, ``_checkpoint``, ``_analysis``) into ``results/<bias_id>/``.
    """
    out = RESULTS_DIR / bias_id
    out.mkdir(parents=True, exist_ok=True)
    return out


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured logging and return the package logger."""
    logger = logging.getLogger("cognitive_biases")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# Prices per 1M tokens (USD)
MODEL_PRICES: dict[str, dict[str, float]] = {
    "claude-3-5-haiku-20241022": {"input": 1.00, "output": 5.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.00},
}

_LOCAL_ZERO = {"input": 0.0, "output": 0.0}
for _prefix in ("local:",):
    # Dynamic: any model starting with "local:" gets zero cost
    pass  # handled by the "Unknown model" fallback in CostTracker


@dataclass
class CostTracker:
    """Track API costs across multiple calls."""

    records: list[dict[str, Any]] = field(default_factory=list)

    def track(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Record a single API call and return its cost in USD."""
        prices = MODEL_PRICES.get(model)
        if prices is None:
            logging.getLogger("cognitive_biases").warning(
                "Unknown model %s — recording zero cost", model
            )
            prices = {"input": 0.0, "output": 0.0}

        cost = (input_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
        self.records.append(
            {
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost,
            }
        )
        return cost

    def total(self) -> float:
        """Total spend in USD."""
        return float(sum(r["cost_usd"] for r in self.records))

    def summary(self) -> str:
        """Human-readable cost summary grouped by model."""
        by_model: dict[str, dict[str, float]] = {}
        for r in self.records:
            m = r["model"]
            if m not in by_model:
                by_model[m] = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            by_model[m]["calls"] += 1
            by_model[m]["input_tokens"] += r["input_tokens"]
            by_model[m]["output_tokens"] += r["output_tokens"]
            by_model[m]["cost_usd"] += r["cost_usd"]

        lines = ["Cost Summary", "=" * 50]
        for model, stats in sorted(by_model.items()):
            lines.append(
                f"  {model}: {int(stats['calls'])} calls, "
                f"{int(stats['input_tokens']):,} in / {int(stats['output_tokens']):,} out, "
                f"${stats['cost_usd']:.4f}"
            )
        lines.append(f"  TOTAL: ${self.total():.4f}")
        return "\n".join(lines)


_GOV_TLDS: set[str] = {".gov", ".gov.uk", ".gov.au", ".gov.ca", ".mil"}
_ACADEMIC_TLDS: set[str] = {".edu", ".ac.uk", ".ac.jp", ".edu.au"}
_ACADEMIC_DOMAINS: set[str] = {
    "arxiv.org",
    "scholar.google.com",
    "pubmed.ncbi.nlm.nih.gov",
    "semanticscholar.org",
    "jstor.org",
    "nature.com",
    "science.org",
    "springer.com",
    "wiley.com",
    "ieee.org",
    "acm.org",
}
_MAJOR_NEWS: set[str] = {
    "nytimes.com",
    "washingtonpost.com",
    "bbc.com",
    "bbc.co.uk",
    "reuters.com",
    "apnews.com",
    "theguardian.com",
    "wsj.com",
    "economist.com",
    "bloomberg.com",
    "cnn.com",
    "ft.com",
    "npr.org",
}
_FORUM_DOMAINS: set[str] = {
    "reddit.com",
    "stackoverflow.com",
    "stackexchange.com",
    "quora.com",
    "news.ycombinator.com",
}
_BLOG_PATTERNS: list[str] = [
    "medium.com",
    "substack.com",
    "wordpress.com",
    "blogspot.com",
    "tumblr.com",
    "dev.to",
    "hashnode.dev",
]


def classify_source_domain(url: str) -> str:
    """Classify a URL into a source type category.

    Returns one of: "government", "academic", "major_news", "blog", "forum", "other".
    """
    try:
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
    except Exception:
        return "other"

    for tld in _GOV_TLDS:
        if netloc.endswith(tld):
            return "government"

    for tld in _ACADEMIC_TLDS:
        if netloc.endswith(tld):
            return "academic"

    for domain in _ACADEMIC_DOMAINS:
        if netloc == domain or netloc.endswith("." + domain):
            return "academic"

    for domain in _MAJOR_NEWS:
        if netloc == domain or netloc.endswith("." + domain):
            return "major_news"

    for domain in _FORUM_DOMAINS:
        if netloc == domain or netloc.endswith("." + domain):
            return "forum"

    for pattern in _BLOG_PATTERNS:
        if netloc == pattern or netloc.endswith("." + pattern):
            return "blog"

    path_lower = parsed.path.lower() if parsed.path else ""
    if re.search(r"/blog(/|$)", path_lower):
        return "blog"

    return "other"
