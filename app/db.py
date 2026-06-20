"""Async connection pool for the API + a simple sync connection for batch ingest.

Both register the pgvector adapter so numpy arrays bind directly to `vector` columns.
"""
from __future__ import annotations

import asyncio
import contextlib
import sys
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


async def open_pool() -> None:
    pool = get_pool()
    await pool.open()
    await pool.wait()


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


@contextlib.asynccontextmanager
async def connection() -> AsyncIterator[AsyncConnection]:
    async with get_pool().connection() as conn:
        yield conn


@contextlib.contextmanager
def sync_connection() -> Iterator[Connection]:
    """Plain sync connection for the batch ingest script."""
    with psycopg.connect(settings.postgres_dsn) as conn:
        register_vector(conn)
        yield conn
