"""Persistent state of the NimbusDesk domain service (separate database `nimbus_domain`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from psycopg import errors
from psycopg_pool import AsyncConnectionPool

DEFAULT_NS = "default"

SCHEMA = """
create table if not exists identities(
  user_id text primary key, tenant_id text not null, role text not null check (role in ('user','operator')));
create table if not exists accounts(
  tenant_id text primary key, name text not null, plan text not null, region text not null,
  storage_used_gib numeric not null, storage_limit_gib numeric not null);
create table if not exists service_statuses(
  service_id text not null, region text not null, status text not null, incident_id text, description text not null,
  primary key (service_id, region));
create table if not exists namespaces(
  namespace text primary key, seeded_at timestamptz not null default now(), next_ticket int not null default 1000);
create table if not exists tickets(
  namespace text not null, ticket_id text not null, user_id text not null, tenant_id text not null,
  service_id text not null, subject text not null, description text not null, priority text not null,
  status text not null, origin text not null, created_at timestamptz not null default now(),
  primary key (namespace, ticket_id));
create table if not exists idempotency(
  namespace text not null, user_id text not null, key text not null, request_hash text not null,
  ticket_id text not null, created_at timestamptz not null default now(),
  primary key (namespace, user_id, key));
create table if not exists faults(
  namespace text not null, kind text not null, remaining int not null, primary key (namespace, kind));
"""


class IdempotencyConflict(Exception):
    """Same idempotency key reused with different content."""


def load_state(data_dir: Path) -> dict[str, Any]:
    return json.loads((data_dir / "service_state.json").read_text(encoding="utf-8"))


def request_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class DomainStore:
    def __init__(self, pool: AsyncConnectionPool, state: dict[str, Any]) -> None:
        self.pool = pool
        self.state = state

    async def migrate(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA)

    async def seed(self) -> dict[str, int]:
        """Idempotent: reference data is upserted, seed tickets inserted only if missing; API tickets untouched."""
        s = self.state
        async with self.pool.connection() as conn, conn.transaction():
            for i in s["identities"]:
                await conn.execute(
                    "insert into identities values (%s,%s,%s) on conflict (user_id) do update set "
                    "tenant_id=excluded.tenant_id, role=excluded.role",
                    (i["user_id"], i["tenant_id"], i["role"]),
                )
            for a in s["accounts"]:
                await conn.execute(
                    "insert into accounts values (%s,%s,%s,%s,%s,%s) on conflict (tenant_id) do update set "
                    "name=excluded.name, plan=excluded.plan, region=excluded.region, "
                    "storage_used_gib=excluded.storage_used_gib, storage_limit_gib=excluded.storage_limit_gib",
                    (a["tenant_id"], a["name"], a["plan"], a["region"], a["storage_used_gib"], a["storage_limit_gib"]),
                )
            for st in s["service_statuses"]:
                await conn.execute(
                    "insert into service_statuses values (%s,%s,%s,%s,%s) on conflict (service_id, region) do update "
                    "set status=excluded.status, incident_id=excluded.incident_id, description=excluded.description",
                    (st["service_id"], st["region"], st["status"], st["incident_id"], st["description"]),
                )
            inserted = await self._seed_namespace(conn, DEFAULT_NS)
            cur = await conn.execute("select count(*) as n from tickets where namespace=%s", (DEFAULT_NS,))
            total = (await cur.fetchone())["n"]  # type: ignore[index]
        return {"seed_tickets_inserted": inserted, "tickets_total": total}

    async def _seed_namespace(self, conn: Any, ns: str) -> int:
        await conn.execute("insert into namespaces(namespace) values (%s) on conflict do nothing", (ns,))
        n = 0
        for t in self.state["tickets"]:
            cur = await conn.execute(
                "insert into tickets(namespace,ticket_id,user_id,tenant_id,service_id,subject,description,priority,"
                "status,origin) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,'seed') on conflict do nothing",
                (ns, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"], t["subject"],
                 t["description"], t["priority"], t["status"]),
            )
            n += cur.rowcount
        return n

    async def ensure_namespace(self, ns: str) -> None:
        async with self.pool.connection() as conn:
            cur = await conn.execute("select 1 from namespaces where namespace=%s", (ns,))
            if await cur.fetchone() is None:
                async with conn.transaction():
                    await self._seed_namespace(conn, ns)

    async def identity(self, user_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute("select user_id, tenant_id, role from identities where user_id=%s", (user_id,))
            return await cur.fetchone()

    async def account(self, tenant_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "select tenant_id, name, plan, region, storage_used_gib::float, storage_limit_gib::float "
                "from accounts where tenant_id=%s", (tenant_id,))
            return await cur.fetchone()

    async def service_status(self, service_id: str, region: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "select service_id, region, status, incident_id, description from service_statuses "
                "where service_id=%s and region=%s", (service_id, region))
            return await cur.fetchone()

    async def known_services(self) -> set[str]:
        async with self.pool.connection() as conn:
            cur = await conn.execute("select distinct service_id from service_statuses")
            return {r["service_id"] for r in await cur.fetchall()}

    async def ticket(self, ns: str, ticket_id: str) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "select ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, origin, "
                "created_at::text from tickets where namespace=%s and ticket_id=%s", (ns, ticket_id))
            return await cur.fetchone()

    async def list_tickets(self, ns: str, tenant_id: str | None = None, user_id: str | None = None) -> list[dict]:
        sql = ("select ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, origin, "
               "created_at::text from tickets where namespace=%s")
        params: list[Any] = [ns]
        if tenant_id:
            sql += " and tenant_id=%s"
            params.append(tenant_id)
        if user_id:
            sql += " and user_id=%s"
            params.append(user_id)
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql + " order by created_at, ticket_id", params)
            return await cur.fetchall()

    async def create_ticket(
        self, ns: str, ident: dict[str, Any], key: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        """Create a ticket exactly once per (namespace, user, key). Returns (ticket, replayed)."""
        h = request_hash(payload)
        for _ in range(2):  # second pass resolves a concurrent insert of the same key
            try:
                async with self.pool.connection() as conn, conn.transaction():
                    cur = await conn.execute(
                        "select request_hash, ticket_id from idempotency where namespace=%s and user_id=%s and key=%s "
                        "for update", (ns, ident["user_id"], key))
                    row = await cur.fetchone()
                    if row:
                        if row["request_hash"] != h:
                            raise IdempotencyConflict(key)
                        t = await (await conn.execute(
                            "select ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, "
                            "origin, created_at::text from tickets where namespace=%s and ticket_id=%s",
                            (ns, row["ticket_id"]))).fetchone()
                        return t, True  # type: ignore[return-value]
                    cur = await conn.execute(
                        "update namespaces set next_ticket=next_ticket+1 where namespace=%s returning next_ticket",
                        (ns,))
                    num = (await cur.fetchone())["next_ticket"]  # type: ignore[index]
                    tid = f"T{num}"
                    await conn.execute(
                        "insert into tickets(namespace,ticket_id,user_id,tenant_id,service_id,subject,description,"
                        "priority,status,origin) values (%s,%s,%s,%s,%s,%s,%s,%s,'open','api')",
                        (ns, tid, ident["user_id"], ident["tenant_id"], payload["service_id"], payload["subject"],
                         payload["description"], payload["priority"]))
                    await conn.execute(
                        "insert into idempotency(namespace,user_id,key,request_hash,ticket_id) values (%s,%s,%s,%s,%s)",
                        (ns, ident["user_id"], key, h, tid))
                    t = await (await conn.execute(
                        "select ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, "
                        "origin, created_at::text from tickets where namespace=%s and ticket_id=%s",
                        (ns, tid))).fetchone()
                    return t, False  # type: ignore[return-value]
            except errors.UniqueViolation:
                continue
        raise RuntimeError("idempotency race could not be resolved")

    async def set_fault(self, ns: str, kind: str, count: int) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(
                "insert into faults values (%s,%s,%s) on conflict (namespace,kind) do update set remaining=excluded.remaining",
                (ns, kind, count))

    async def take_fault(self, ns: str, kind: str) -> bool:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "update faults set remaining=remaining-1 where namespace=%s and kind=%s and remaining>0 returning 1",
                (ns, kind))
            return await cur.fetchone() is not None
