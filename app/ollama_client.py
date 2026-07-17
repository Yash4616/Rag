"""Retry wrapper for Ollama calls.

The local Ollama server flaps (machine sleep, restarts, brief resource starvation), surfacing as
ConnectionError / httpx transport errors mid-run. A few retries with exponential backoff let long
eval/serving runs survive a brief outage instead of crashing.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import httpx

_TRANSIENT: tuple[type[Exception], ...] = (ConnectionError, TimeoutError, OSError, httpx.HTTPError)


def with_retry[T](fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 1.0) -> T:
    """Call `fn`, retrying transient connection errors with backoff; re-raise after `attempts`."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except _TRANSIENT as exc:
            last = exc
            if i < attempts - 1:
                time.sleep(base_delay * (2**i))
    assert last is not None
    raise last
