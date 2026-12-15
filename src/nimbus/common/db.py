"""Small async Postgres helpers (psycopg 3 pool)."""

from __future__ import annotations

from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


async def open_pool(url: str, min_size: int = 1, max_size: int = 10) -> AsyncConnectionPool:
    pool = AsyncConnectionPool(
        url, min_size=min_size, max_size=max_size, open=False, kwargs={"row_factory": dict_row, "autocommit": True}
    )
    await pool.open(wait=True, timeout=30)
    return pool


async def ensure_database(admin_url: str, dbname: str) -> None:
    """Create a database if it does not exist (used for the test databases)."""
    async with await AsyncConnection.connect(admin_url, autocommit=True) as conn:
        cur = await conn.execute("select 1 from pg_database where datname=%s", (dbname,))
        if await cur.fetchone() is None:
            await conn.execute(f'create database "{dbname}"')  # dbname comes from trusted config only


async def fetchone(pool: AsyncConnectionPool, sql: str, params: Any = None) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return await cur.fetchone()  # type: ignore[return-value]


async def fetchall(pool: AsyncConnectionPool, sql: str, params: Any = None) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return await cur.fetchall()  # type: ignore[return-value]


async def execute(pool: AsyncConnectionPool, sql: str, params: Any = None) -> None:
    async with pool.connection() as conn:
        await conn.execute(sql, params)
