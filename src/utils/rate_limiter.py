"""Rate limiting, error classification, and exponential backoff retry utility."""

from __future__ import annotations

import functools
import logging
import random
import socket
import time
from typing import Any, Callable, Optional, Sequence, Tuple, Type, TypeVar

from src.llm.base import ProviderError

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def extract_status_code(exc: BaseException) -> Optional[int]:
    """Extract HTTP status code from an exception if present."""
    for attr in ("status_code", "http_status", "status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    resp = getattr(exc, "response", None)
    if resp is not None:
        for attr in ("status_code", "http_status", "status"):
            val = getattr(resp, attr, None)
            if isinstance(val, int):
                return val
            if isinstance(val, str) and val.isdigit():
                return int(val)
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    if isinstance(code, str) and code.isdigit():
        return int(code)
    return None


def extract_error_text(exc: BaseException) -> str:
    """Extract combined lower-cased error string from exception, message, body, and response."""
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(str(body))
    code_attr = getattr(exc, "code", None)
    if code_attr is not None:
        parts.append(str(code_attr))
    resp = getattr(exc, "response", None)
    if resp is not None:
        parts.append(str(resp))
        text = getattr(resp, "text", None)
        if text:
            parts.append(str(text))
    return " ".join(parts).lower()


def classify_permanent_error(
    exc: BaseException,
    provider_name: str = "OpenAI",
) -> Optional[str]:
    """Classify whether an exception is a permanent, non-retryable provider error.

    Permanent errors:
      - HTTP 401 / 403 (Authentication/Authorization)
      - HTTP 429 with 'insufficient_quota' or 'no credits' (Quota exhausted)
      - HTTP 400 (Bad request)

    Returns:
      Error message string if permanent, or None if transient/retryable.
    """
    if isinstance(exc, ProviderError):
        return str(exc)

    status_code = extract_status_code(exc)
    err_text = extract_error_text(exc)
    exc_type = type(exc).__name__.lower()

    is_anthropic = (
        "anthropic" in provider_name.lower()
        or "claude" in provider_name.lower()
        or "anthropic" in exc_type
    )
    provider_label = "Anthropic" if is_anthropic else "OpenAI"
    billing_url = (
        "https://console.anthropic.com/settings/billing"
        if is_anthropic
        else "https://platform.openai.com/account/billing"
    )

    # 1. Quota exhaustion: 429 with quota message or explicit keywords
    quota_keywords = (
        "insufficient_quota",
        "no credits",
        "credit balance",
        "credit_balance_too_low",
        "exceeded your current quota",
    )
    if any(kw in err_text for kw in quota_keywords):
        return f"{provider_label} quota exhausted: add credits at {billing_url}"

    # 2. Authentication / Authorization: 401 or 403
    if (
        status_code in (401, 403)
        or "authenticationerror" in exc_type
        or "permissiondeniederror" in exc_type
        or any(k in err_text for k in ("invalid api key", "unauthorized", "invalid_api_key", "forbidden"))
    ):
        return f"{provider_label} authentication/authorization error: {exc}"

    # 3. Bad Request: 400
    if (
        status_code == 400
        or "badrequesterror" in exc_type
        or ("bad request" in err_text and ("400" in err_text or status_code is None))
    ):
        return f"{provider_label} bad request error: {exc}"

    return None


def is_transient_error(exc: BaseException) -> bool:
    """Check if an exception is transient (rate limit without quota, timeout, connection, 5xx)."""
    status_code = extract_status_code(exc)
    err_text = extract_error_text(exc)
    exc_type = type(exc).__name__.lower()

    # 5xx server errors
    if status_code is not None and 500 <= status_code < 600:
        return True
    if any(
        kw in err_text
        for kw in (
            "500",
            "502",
            "503",
            "504",
            "529",
            "internal server error",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            "overloaded",
        )
    ):
        return True

    # 429 rate limits (without quota keywords, which are already filtered out by classify_permanent_error)
    if (
        status_code == 429
        or "ratelimit" in exc_type
        or "rate limit" in err_text
        or "429" in err_text
    ):
        return True

    # Timeouts
    if (
        isinstance(exc, (TimeoutError, socket.timeout))
        or "timeout" in exc_type
        or "timeoutexception" in exc_type
        or "timeout" in err_text
        or "timed out" in err_text
    ):
        return True

    # Connection errors
    if (
        isinstance(exc, (ConnectionError, socket.error))
        or "connecterror" in exc_type
        or "connectionerror" in exc_type
        or any(
            kw in err_text
            for kw in (
                "connection error",
                "connection reset",
                "connection refused",
                "connect error",
                "network failure",
            )
        )
    ):
        return True

    return False


def with_retry(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator to retry a function call with exponential backoff and jitter.

    Permanent errors (401/403, 429 with quota, 400) immediately raise ProviderError
    without retrying. Transient errors (rate limits without quota, timeouts,
    connection errors, 5xx) are retried up to max_retries attempts.

    Args:
        max_retries: Maximum number of attempts before raising the exception.
        initial_delay: Delay in seconds before the first retry.
        backoff_factor: Multiplier applied to delay after each retry.
        max_delay: Maximum delay ceiling in seconds.
        jitter: Whether to add random jitter to the sleep duration to avoid thundering herd.
        retryable_exceptions: Tuple of exception types to catch and retry.

    Returns:
        Decorated function.
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = initial_delay
            attempt = 0

            # Determine provider name if possible
            provider_name = "OpenAI"
            if args:
                first_arg = args[0]
                provider_name = getattr(
                    first_arg,
                    "provider_name",
                    getattr(first_arg, "__class__", type(first_arg)).__name__,
                )

            while True:
                try:
                    return func(*args, **kwargs)
                except BaseException as e:
                    # 1. Check permanent error first: NEVER retry permanent errors
                    perm_msg = classify_permanent_error(e, provider_name=provider_name)
                    if perm_msg is not None:
                        logger.error("Permanent provider error: %s", perm_msg)
                        if isinstance(e, ProviderError):
                            raise
                        raise ProviderError(perm_msg) from e

                    # 2. Check if transient / retryable
                    # Retry only on rate limits, timeouts, connection errors, and 5xx
                    if not is_transient_error(e) and retryable_exceptions == (Exception,):
                        raise
                    if not isinstance(e, retryable_exceptions):
                        raise

                    attempt += 1
                    if attempt >= max_retries:
                        logger.error(
                            "Function %s failed after %d attempts. Error: %s",
                            func.__name__,
                            attempt,
                            e,
                        )
                        raise

                    sleep_time = min(delay, max_delay)
                    if jitter:
                        sleep_time = sleep_time * (0.5 + random.random())

                    logger.warning(
                        "Call to %s failed (attempt %d/%d): %s. Retrying in %.2f seconds...",
                        func.__name__,
                        attempt,
                        max_retries,
                        e,
                        sleep_time,
                    )
                    time.sleep(sleep_time)
                    delay *= backoff_factor

        return wrapper  # type: ignore[return-value]

    return decorator
