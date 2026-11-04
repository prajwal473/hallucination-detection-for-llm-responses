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


def extract_quota_id(exc: BaseException) -> Optional[str]:
    """Extract quota ID from exception attributes, response, or error text."""
    for attr in ("quota_id", "quotaId"):
        val = getattr(exc, attr, None)
        if val:
            return str(val)
    err_text = extract_error_text(exc)
    m = re.search(r"quotaId['\":\s]+([a-zA-Z0-9_\-\.]+)", err_text, re.IGNORECASE)
    if m:
        return m.group(1)
    return None


def extract_retry_delay(exc: BaseException) -> Optional[float]:
    """Extract retry delay seconds from exception attributes, response headers, or message text."""
    # 1. Attributes
    for attr in ("retry_delay", "retryDelay"):
        val = getattr(exc, attr, None)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
        if isinstance(val, str):
            m = re.search(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]*)", val)
            if m:
                num = float(m.group(1))
                unit = m.group(2).lower()
                if unit.startswith("h"):
                    return num * 3600.0
                elif unit.startswith("m") and not unit.startswith("ms"):
                    return num * 60.0
                return num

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

    # 3. Message text patterns (e.g. 'retry after 43.5s', 'retryDelay: 20s', 'retryDelay: "75200s"')
    err_text = extract_error_text(exc)
    patterns = [
        r"retry\s*after\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)",
        r"retrydelay['\":\s]+(\d+(?:\.\d+)?)\s*([a-zA-Z]*)",
        r"please\s*retry\s*after\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)",
        r"wait\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)",
    ]
    for pat in patterns:
        m = re.search(pat, err_text, re.IGNORECASE)
        if m:
            try:
                num = float(m.group(1))
                unit = m.group(2).lower()
                if unit.startswith("h"):
                    return num * 3600.0
                elif unit.startswith("m") and not unit.startswith("ms"):
                    return num * 60.0
                return num
            except ValueError:
                pass

    return None


def classify_permanent_error(
    exc: BaseException,
    provider_name: str = "OpenAI",
    model: Optional[str] = None,
) -> Optional[str]:
    """Classify whether an exception is a permanent, non-retryable provider error.

    Permanent errors:
      - QuotaId / message for "PerDay" / "per day" (Gemini daily free-tier quota)
      - Retry delay exceeding 120s cap
      - HTTP 401 / 403 (Authentication/Authorization)
      - HTTP 400 (Bad request / INVALID_ARGUMENT)
      - General quota exhaustion for OpenAI/Anthropic (insufficient_quota / no credits)

    Transient errors (NEVER permanent):
      - PerMinute / requests_per_minute rate limits with retryDelay <= 120s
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

    # Resolve model for messages
    model_str = model
    if not model_str:
        m_match = re.search(r"models/([a-zA-Z0-9_\-\.]+)", err_text, re.IGNORECASE)
        if m_match:
            model_str = m_match.group(1)
        else:
            m_match2 = re.search(r"\b(gemini-[a-zA-Z0-9_\-\.]+)", err_text, re.IGNORECASE)
            if m_match2:
                model_str = m_match2.group(1)
    if not model_str:
        model_str = "gemini" if is_gemini else provider_label.lower()

    quota_id = extract_quota_id(exc) or ""
    quota_combined = f"{quota_id} {err_text}".lower()

    # 1. Check quotaId / message for "PerDay" / "per day" FIRST!
    daily_quota_indicators = (
        "perday",
        "per day",
        "requests_per_day",
        "requests per day",
        "daily quota",
        "daily limit",
    )
    if any(ind in quota_combined for ind in daily_quota_indicators):
        if is_gemini:
            delay_sec = extract_retry_delay(exc)
            if delay_sec is not None:
                if delay_sec >= 3600:
                    delay_str = f"{int(round(delay_sec / 3600))}h"
                elif delay_sec >= 60:
                    delay_str = f"{int(round(delay_sec / 60))}m"
                else:
                    delay_str = f"{int(delay_sec)}s"
            else:
                delay_str = "24h"
            return (
                f"Gemini daily free-tier quota exhausted for {model_str}; "
                f"resets in ~{delay_str}; try another model or tomorrow"
            )
        return f"{provider_label} daily quota exhausted: check quotas or upgrade at {billing_url}"

    # 2. Cap any parsed retry delay at 120s; if a delay exceeds the cap, raise ProviderError instead of sleeping
    parsed_delay = extract_retry_delay(exc)
    if parsed_delay is not None and parsed_delay > 120.0:
        if is_gemini:
            if parsed_delay >= 3600:
                d_str = f"{int(round(parsed_delay / 3600))}h"
            elif parsed_delay >= 60:
                d_str = f"{int(round(parsed_delay / 60))}m"
            else:
                d_str = f"{int(parsed_delay)}s"
            return (
                f"Gemini daily free-tier quota exhausted for {model_str}; "
                f"resets in ~{d_str}; try another model or tomorrow"
            )
        return f"{provider_label} retry delay of {parsed_delay:.0f}s exceeds maximum cap (120s)"

    # 3. Per-minute rate limits and retryDelay <= 120s indicators are ALWAYS transient
    per_minute_indicators = (
        "perminute",
        "per minute",
        "requests_per_minute",
        "requests per minute",
        "retrydelay",
        "retry-after",
        "retry after",
    )
    if any(ind in quota_combined for ind in per_minute_indicators):
        return None

    # 4. General quota exhaustion (OpenAI / Anthropic): 429 with quota message or explicit keywords
    quota_keywords = (
        "insufficient_quota",
        "no credits",
        "credit balance",
        "credit_balance_too_low",
        "exceeded your current quota",
    )
    if any(kw in err_text for kw in quota_keywords):
        return f"{provider_label} quota exhausted: add credits at {billing_url}"

    # 5. Authentication / Authorization: 401 or 403 or PERMISSION_DENIED / API_KEY_INVALID
    auth_keywords = (
        "invalid api key",
        "unauthorized",
        "invalid_api_key",
        "forbidden",
        "api_key_invalid",
        "permission_denied",
        "authentication",
    )
    if status_code in (401, 403) or any(kw in err_text for kw in auth_keywords):
        return f"{provider_label} authentication/authorization error: {exc}"

    # 6. Bad Request: 400 or INVALID_ARGUMENT (non-retryable client error)
    bad_req_keywords = (
        "invalid_argument",
        "bad request",
        "model_not_found",
    )
    if status_code == 400 or any(kw in err_text for kw in bad_req_keywords):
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
            model_name = None
            if args:
                first_arg = args[0]
                provider_name = getattr(
                    first_arg,
                    "provider_name",
                    getattr(first_arg, "__class__", type(first_arg)).__name__,
                )
                model_name = getattr(first_arg, "model", None) or getattr(first_arg, "model_name", None)

            while True:
                try:
                    return func(*args, **kwargs)
                except BaseException as e:
                    # 1. Check permanent error first: NEVER retry permanent errors
                    perm_msg = classify_permanent_error(e, provider_name=provider_name, model=model_name)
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

                    # Check for explicit retryDelay in error message/headers (capped at 120s)
                    parsed_delay = extract_retry_delay(e)
                    if parsed_delay is not None:
                        if parsed_delay > 120.0:
                            raise ProviderError(
                                f"Retry delay of {parsed_delay:.0f}s exceeds maximum cap (120s)"
                            )
                        sleep_time = min(parsed_delay, 120.0) + (random.uniform(0.5, 1.5) if jitter else 0.0)
                    else:
                        if is_503 and attempt == 1 and delay < 2.0:
                            delay = 2.0
                        sleep_time = min(delay, effective_max_delay, 120.0)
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
