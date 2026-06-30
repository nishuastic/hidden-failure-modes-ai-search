from __future__ import annotations

import functools
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_SRC = Path(__file__).resolve().parent
SEARCHDRIFT_ROOT = _SRC.parent
PROJECT_ROOT = next(p for p in _SRC.parents if (p / ".git").exists())


def setup_logging(level: int = logging.INFO) -> None:
    """Configure structured logging with timestamps."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Suppress noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def get_env_or_raise(key: str) -> str:
    """Get an environment variable or raise a clear error."""
    value = os.environ.get(key)
    if not value:
        msg = f"Missing required environment variable: {key}"
        raise OSError(msg)
    return value


def retry(
    max_attempts: int = 3,
    base_delay: float = 2.0,
    retryable_status_codes: tuple[int, ...] = (429, 500, 502, 503, 504),
) -> Callable[[F], F]:
    """Retry decorator with exponential backoff.

    Retries on:
    - HTTP status codes in retryable_status_codes (429, 5xx)
    - ConnectionError, TimeoutError
    - httpx.HTTPStatusError with matching status codes
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    last_exception = exc
                    # Check if this is a retryable error
                    if _is_retryable(exc, retryable_status_codes):
                        delay = base_delay * (2 ** (attempt - 1))
                        logger.warning(
                            "Attempt %d/%d failed for %s: %s. Retrying in %.1fs...",
                            attempt,
                            max_attempts,
                            func.__name__,
                            exc,
                            delay,
                        )
                        if attempt < max_attempts:
                            time.sleep(delay)
                    else:
                        # Non-retryable error — raise immediately
                        raise
            # All attempts exhausted
            assert last_exception is not None
            raise last_exception

        return wrapper  # type: ignore[return-value]

    return decorator


# HTTP status codes that should never be retried (auth, billing, client errors)
NEVER_RETRY_STATUS_CODES = frozenset({401, 402, 403, 404, 422})

# Error class names / substrings that indicate quota/billing — never retry
NEVER_RETRY_ERROR_PATTERNS = (
    "usagelimitexceeded",
    "quota",
    "billing",
    "payment",
    "unauthorized",
    "forbidden",
)


def _is_retryable(exc: Exception, status_codes: tuple[int, ...]) -> bool:
    """Check if an exception is retryable."""
    # First check: never retry auth/billing/quota errors regardless of type
    exc_name = type(exc).__name__.lower()
    exc_msg = str(exc).lower()
    if any(p in exc_name or p in exc_msg for p in NEVER_RETRY_ERROR_PATTERNS):
        return False

    # Connection and timeout errors are always retryable
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True

    # Check httpx.HTTPStatusError
    try:
        import httpx

        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            if code in NEVER_RETRY_STATUS_CODES:
                return False
            return code in status_codes
    except ImportError:
        pass

    # Check for status_code attribute (generic HTTP errors)
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        if status_code in NEVER_RETRY_STATUS_CODES:
            return False
        return status_code in status_codes

    return False
