"""Async connection pool for the API + a simple sync connection for batch ingest.

Both register the pgvector adapter so numpy arrays bind directly to `vector` columns.
"""
from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from collections.abc import AsyncIterator, Iterator

import psycopg
from pgvector.psycopg import register_vector, register_vector_async
from psycopg import AsyncConnection, Connection
from psycopg_pool import AsyncConnectionPool

from app.config import settings

# psycopg's async pool is incompatible with Windows' default ProactorEventLoop;
# switch the whole process to SelectorEventLoop (covers the eval harness and uvicorn).
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

_pool: AsyncConnectionPool | None = None


async def _configure_async(conn: AsyncConnection) -> None:
    await register_vector_async(conn)


def get_pool() -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        _pool = AsyncConnectionPool(
            conninfo=settings.postgres_dsn,
            min_size=1,
            max_size=10,
            open=False,
            configure=_configure_async,
            # Validate (and transparently reconnect) on checkout — long LLM gaps between
            # queries let Docker/Windows drop idle TCP connections.
            check=AsyncConnectionPool.check_connection,
            max_idle=30.0,
        )
    return _pool


async def open_pool(attempts: int = 3) -> None:
    """Open the pool, retrying if Postgres is briefly unreachable at startup (Docker booting)."""
    global _pool
    from psycopg_pool import PoolTimeout

    last: Exception | None = None
    for attempt in range(attempts):
        pool = get_pool()
        try:
            await pool.open()
            await pool.wait(timeout=20)
            return
        except PoolTimeout as exc:
            last = exc
            await pool.close()
            _pool = None
            if attempt < attempts - 1:
                await asyncio.sleep(3)
    assert last is not None
    raise last


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@contextlib.asynccontextmanager
async def connection() -> AsyncIterator[AsyncConnection]:
    async with get_pool().connection() as conn:
        yield conn


def _sync_connect(attempts: int = 5, base_delay: float = 2.0) -> Connection:
    """Open a sync connection, retrying a transient Postgres outage (Docker restart / sleep)."""
    last: psycopg.OperationalError | None = None
    for attempt in range(attempts):
        try:
            return psycopg.connect(settings.postgres_dsn, connect_timeout=10)
        except psycopg.OperationalError as exc:
            last = exc
            if attempt < attempts - 1:
                time.sleep(base_delay * (attempt + 1))
    assert last is not None
    raise last


@contextlib.contextmanager
def sync_connection() -> Iterator[Connection]:
    """Plain sync connection for the batch ingest script (with connect-retry)."""
    with _sync_connect() as conn:
        register_vector(conn)
        yield conn
