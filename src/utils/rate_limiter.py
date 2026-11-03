"""Rate limiting and exponential backoff retry utility."""

from __future__ import annotations

import functools
import logging
import random
import time
from typing import Any, Callable, Sequence, Tuple, Type, TypeVar

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


def with_retry(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator to retry a function call with exponential backoff and jitter.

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

            while True:
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    attempt += 1
                    if attempt > max_retries:
                        logger.error(
                            "Function %s failed after %d retries. Error: %s",
                            func.__name__,
                            max_retries,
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
