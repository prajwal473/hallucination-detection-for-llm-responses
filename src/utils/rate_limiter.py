"""Rate limiting, error classification, RPM throttling, and exponential backoff retry utility."""

from __future__ import annotations

import functools
import logging
import random
import re
import socket
import threading
import time
from typing import Any, Callable, Optional, Sequence, Tuple, Type, TypeVar

from src.llm.base import ProviderError

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


class RequestThrottler:
    """Thread-safe requests-per-minute (RPM) throttle."""

    def __init__(self, max_requests_per_minute: Optional[int] = None) -> None:
        self.rpm = max_requests_per_minute
        self.interval = (60.0 / self.rpm) if (self.rpm and self.rpm > 0) else 0.0
        self._lock = threading.Lock()
        self._last_call_time = 0.0

    def acquire(self) -> None:
        """Block if needed until the interval corresponding to max_requests_per_minute has elapsed."""
        if not self.rpm or self.rpm <= 0 or self.interval <= 0:
            return

        with self._lock:
            now = time.time()
            elapsed = now - self._last_call_time
            if elapsed < self.interval:
                sleep_needed = self.interval - elapsed
                time.sleep(sleep_needed)
                self._last_call_time = time.time()
            else:
                self._last_call_time = now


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


def extract_retry_delay(exc: BaseException) -> Optional[float]:
    """Extract retry delay seconds from exception attributes, response headers, or message text."""
    # 1. Attributes
    for attr in ("retry_delay", "retryDelay"):
        val = getattr(exc, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
        if isinstance(val, str):
            m = re.search(r"(\d+(?:\.\d+)?)", val)
            if m:
                return float(m.group(1))

    # 2. Response headers if present
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None)
        if headers and hasattr(headers, "get"):
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra:
                try:
                    return float(ra)
                except ValueError:
                    pass

    # 3. Message text patterns (e.g. 'retry after 43.5s', 'retryDelay: 20s')
    err_text = extract_error_text(exc)
    patterns = [
        r"retry\s*after\s*(\d+(?:\.\d+)?)\s*s?",
        r"retrydelay['\":\s]+(\d+(?:\.\d+)?)",
        r"please\s*retry\s*after\s*(\d+(?:\.\d+)?)",
        r"wait\s*(\d+(?:\.\d+)?)\s*s\b",
    ]
    for pat in patterns:
        m = re.search(pat, err_text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass

    return None


def classify_permanent_error(
    exc: BaseException,
    provider_name: str = "OpenAI",
) -> Optional[str]:
    """Classify whether an exception is a permanent, non-retryable provider error.

    Permanent errors:
      - HTTP 401 / 403 (Authentication/Authorization)
      - HTTP 400 (Bad request / INVALID_ARGUMENT)
      - Per-day quota exhaustion (PerDay / requests_per_day / daily quota)
      - General quota exhaustion for OpenAI/Anthropic (insufficient_quota / no credits)

    Transient errors (NEVER permanent):
      - PerMinute / requests_per_minute rate limits
      - Any error with retryDelay / retry-after
      - 5xx / 503 / UNAVAILABLE
      - Timeouts and connection errors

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
    is_gemini = (
        "gemini" in provider_name.lower()
        or "google" in provider_name.lower()
        or "genai" in exc_type
    )
    if is_anthropic:
        provider_label = "Anthropic"
        billing_url = "https://console.anthropic.com/settings/billing"
    elif is_gemini:
        provider_label = "Gemini"
        billing_url = "https://aistudio.google.com/"
    else:
        provider_label = "OpenAI"
        billing_url = "https://platform.openai.com/account/billing"

    # Per-minute rate limits and retryDelay indicators are ALWAYS transient
    per_minute_indicators = (
        "perminute",
        "per minute",
        "requests_per_minute",
        "requests per minute",
        "retrydelay",
        "retry-after",
        "retry after",
    )
    if any(ind in err_text for ind in per_minute_indicators):
        return None

    # 1. Daily quota exhaustion (Gemini & multi-tier): per day, requests_per_day, daily quota
    daily_quota_keywords = (
        "per day",
        "perday",
        "requests_per_day",
        "daily quota",
        "daily limit",
        "requests per day",
    )
    if any(kw in err_text for kw in daily_quota_keywords):
        if is_gemini:
            return (
                "Gemini daily request quota exhausted (PerDay limit reached on Google AI Studio). "
                "Quota resets tomorrow or upgrade to paid tier at https://aistudio.google.com/"
            )
        return f"{provider_label} daily quota exhausted: check quotas or upgrade at {billing_url}"

    # General quota exhaustion (OpenAI / Anthropic): 429 with quota message or explicit keywords
    quota_keywords = (
        "insufficient_quota",
        "no credits",
        "credit balance",
        "credit_balance_too_low",
        "exceeded your current quota",
    )
    if any(kw in err_text for kw in quota_keywords):
        if is_gemini:
            return (
                "Gemini daily request quota exhausted (PerDay limit reached on Google AI Studio). "
                "Quota resets tomorrow or upgrade to paid tier at https://aistudio.google.com/"
            )
        return f"{provider_label} quota exhausted: add credits at {billing_url}"

    # 2. Authentication / Authorization: 401 or 403 or PERMISSION_DENIED / API_KEY_INVALID
    auth_keywords = (
        "invalid api key",
        "unauthorized",
        "invalid_api_key",
        "forbidden",
        "api_key_invalid",
        "permission_denied",
    )
    if (
        status_code in (401, 403)
        or "authenticationerror" in exc_type
        or "permissiondeniederror" in exc_type
        or any(k in err_text for k in auth_keywords)
    ):
        return f"{provider_label} authentication/authorization error: {exc}"

    # 3. Bad Request: 400 or INVALID_ARGUMENT
    if (
        status_code == 400
        or "badrequesterror" in exc_type
        or "invalid_argument" in err_text
        or ("bad request" in err_text and ("400" in err_text or status_code is None))
    ):
        return f"{provider_label} bad request error: {exc}"

    return None


def is_transient_error(exc: BaseException) -> bool:
    """Check if an exception is transient (rate limit without quota, timeout, connection, 5xx)."""
    status_code = extract_status_code(exc)
    err_text = extract_error_text(exc)
    exc_type = type(exc).__name__.lower()

    # 5xx server errors / UNAVAILABLE / INTERNAL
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
            "unavailable",
            "internal",
        )
    ):
        return True

    # 429 rate limits, RESOURCE_EXHAUSTED (per-minute or concurrency)
    # Daily quota errors are already classified as permanent by classify_permanent_error
    if (
        status_code == 429
        or "ratelimit" in exc_type
        or "resource_exhausted" in err_text
        or "resourceexhausted" in exc_type
        or "rate limit" in err_text
        or "429" in err_text
        or "per minute" in err_text
        or "perminute" in err_text
        or "requests_per_minute" in err_text
        or "requests per minute" in err_text
        or "retrydelay" in err_text
        or "retry after" in err_text
    ):
        return True

    # Timeouts
    if (
        isinstance(exc, (TimeoutError, socket.timeout))
        or "timeout" in exc_type
        or "timeoutexception" in exc_type
        or "timeout" in err_text
        or "timed out" in err_text
        or "deadline_exceeded" in err_text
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

    Permanent errors (401/403, 400, daily quota) immediately raise ProviderError
    without retrying. Transient errors (per-minute rate limits, 5xx, timeouts,
    connection errors) are retried with backoff. For 503 / service unavailable,
    up to 5 attempts are made with initial delay of 2s doubling up to 30s. If an
    explicit retryDelay is parsed from the error, it is respected.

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

                    status_code = extract_status_code(e)
                    err_text = extract_error_text(e)
                    is_503 = (
                        status_code == 503
                        or "503" in err_text
                        or "unavailable" in err_text
                        or "overloaded" in err_text
                    )

                    # For 503 errors, allow up to 5 attempts with 2s -> 30s backoff
                    effective_max_attempts = max(max_retries, 5) if is_503 else max_retries
                    effective_max_delay = max(max_delay, 30.0)

                    attempt += 1
                    if attempt >= effective_max_attempts:
                        logger.error(
                            "Function %s failed after %d attempts. Error: %s",
                            func.__name__,
                            attempt,
                            e,
                        )
                        raise

                    # Check for explicit retryDelay in error message/headers
                    parsed_delay = extract_retry_delay(e)
                    if parsed_delay is not None:
                        sleep_time = parsed_delay + (random.uniform(0.5, 1.5) if jitter else 0.0)
                    else:
                        if is_503 and attempt == 1 and delay < 2.0:
                            delay = 2.0
                        sleep_time = min(delay, effective_max_delay)
                        if jitter:
                            sleep_time = sleep_time * (0.5 + random.random())

                    logger.warning(
                        "Call to %s failed (attempt %d/%d): %s. Retrying in %.2f seconds...",
                        func.__name__,
                        attempt,
                        effective_max_attempts,
                        e,
                        sleep_time,
                    )
                    time.sleep(sleep_time)
                    delay *= backoff_factor

        return wrapper  # type: ignore[return-value]

    return decorator
