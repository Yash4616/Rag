from __future__ import annotations

import pytest

from app.ollama_client import with_retry


def test_succeeds_first_try() -> None:
    assert with_retry(lambda: "ok", base_delay=0) == "ok"


def test_retries_then_succeeds() -> None:
    state = {"n": 0}

    def fn() -> str:
        state["n"] += 1
        if state["n"] < 3:
            raise ConnectionError("flap")
        return "ok"

    assert with_retry(fn, attempts=5, base_delay=0) == "ok"
    assert state["n"] == 3


def test_reraises_after_exhausting_attempts() -> None:
    def fn() -> str:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        with_retry(fn, attempts=3, base_delay=0)


def test_does_not_retry_non_transient() -> None:
    state = {"n": 0}

    def fn() -> str:
        state["n"] += 1
        raise ValueError("bug")

    with pytest.raises(ValueError):
        with_retry(fn, attempts=5, base_delay=0)
    assert state["n"] == 1  # ValueError is not transient -> no retry
