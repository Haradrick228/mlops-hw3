"""Application database `nimbus_app`: dialogs, messages, requests and their audit trail,
proposals/confirmations, memory facts (source of truth) and the knowledge-base registry."""

from __future__ import annotations

import json
from typing import Any

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

SCHEMA = """
create table if not exists dialogs(
  id uuid primary key, namespace text not null, user_id text not null, tenant_id text not null,
  created_at timestamptz not null default now());
create table if not exists messages(
  id bigserial primary key, dialog_id uuid not null references dialogs(id), role text not null,
  content text not null, request_id uuid, sources jsonb not null default '[]', created_at timestamptz not null default now());
create index if not exists messages_dialog on messages(dialog_id, id);
create table if not exists requests(
  id uuid primary key, dialog_id uuid not null references dialogs(id), namespace text not null, user_id text not null,
  idempotency_key text, body_hash text not null, status text not null,
  config_name text not null, config_version text not null, prompt_version text not null, model text not null,
  index_version text, trace_id text, started_at timestamptz not null default now(), finished_at timestamptz,
  first_text_ms double precision, duration_ms double precision, llm_calls int not null default 0,
  tool_calls int not null default 0, input_tokens int not null default 0, output_tokens int not null default 0,
  cost_usd double precision not null default 0, cost_estimated boolean not null default false,
  retries int not null default 0, stop_reason text, error text, partial_text text, final_text text);
create unique index if not exists requests_one_running_per_dialog on requests(dialog_id) where status='running';
create unique index if not exists requests_idem on requests(namespace, user_id, dialog_id, idempotency_key)
  where idempotency_key is not null and status in ('running','completed');
create table if not exists llm_calls(
  id bigserial primary key, request_id uuid not null, seq int not null, attempt int not null, model text not null,
  prompt_version text not null, params jsonb not null, input_tokens int, output_tokens int, cached_tokens int,
  tokens_estimated boolean not null default false, ttft_ms double precision, duration_ms double precision,
  status text not null, error text, cost_usd double precision, cost_note text, context_snapshot jsonb not null,
  output_text text, tool_calls jsonb, created_at timestamptz not null default now());
create table if not exists tool_calls(
  id bigserial primary key, request_id uuid not null, seq int not null, name text not null, args jsonb not null,
  status text not null, result jsonb, error text, duration_ms double precision, created_at timestamptz not null default now());
create table if not exists retrievals(
  id bigserial primary key, request_id uuid not null, origin text not null, query text not null, mode text not null,
  filters jsonb not null, index_version text not null, hits jsonb not null, flagged jsonb not null default '[]',
  degraded text, created_at timestamptz not null default now());
create table if not exists proposals(
  id uuid primary key, namespace text not null, dialog_id uuid not null, user_id text not null, tenant_id text not null,
  content jsonb not null, content_hash text not null, status text not null, request_id uuid,
  superseded_by uuid, ticket_id text, created_at timestamptz not null default now());
create table if not exists confirmations(
  namespace text not null, user_id text not null, idempotency_key text not null, proposal_id uuid not null,
  content_hash text not null, status text not null, ticket_id text, error text,
  created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
  primary key (namespace, user_id, idempotency_key));
create table if not exists memory_facts(
  id uuid primary key, namespace text not null, owner_user_id text not null, tenant_id text not null,
  key text not null, value text not null, version int not null, deleted boolean not null default false,
  created_at timestamptz not null default now(), updated_at timestamptz not null default now(),
  unique (namespace, owner_user_id, key));
create table if not exists kb_documents(
  document_id text not null, version int not null, title text not null, text text not null, scope text not null,
  tenant_id text, status text not null, source_kind text not null, text_sha text not null, active boolean not null,
  ingested_at timestamptz not null default now(), primary key (document_id, version));
create table if not exists kb_chunks(
  chunk_id text primary key, document_id text not null, version int not null, chunk_no int not null,
  char_start int not null, char_end int not null, text text not null, scope text not null, tenant_id text,
  source_kind text not null, active boolean not null, embed_model text not null, index_version text not null);
create table if not exists kb_index_state(id int primary key default 1, index_version text not null,
  corpus_sha text not null, embed_model text not null, updated_at timestamptz not null default now());
"""


def j(value: Any) -> Jsonb:
    return Jsonb(value)


class AppStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self.pool = pool

    async def migrate(self) -> None:
        async with self.pool.connection() as conn:
            await conn.execute(SCHEMA)
            # a crash/restart cannot leave requests "running" forever; partial text never becomes history
            await conn.execute(
                "update requests set status='failed', error='interrupted_by_restart', finished_at=now() "
                "where status='running'")

    async def one(self, sql: str, params: Any = None) -> dict[str, Any] | None:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchone()  # type: ignore[return-value]

    async def all(self, sql: str, params: Any = None) -> list[dict[str, Any]]:
        async with self.pool.connection() as conn:
            return await (await conn.execute(sql, params)).fetchall()  # type: ignore[return-value]

    async def exec(self, sql: str, params: Any = None) -> int:
        async with self.pool.connection() as conn:
            return (await conn.execute(sql, params)).rowcount

    # ---- audit records
    async def add_llm_call(self, **f: Any) -> None:
        f["params"], f["context_snapshot"], f["tool_calls"] = j(f["params"]), j(f["context_snapshot"]), j(
            f.get("tool_calls"))
        cols = ",".join(f)
        await self.exec(f"insert into llm_calls({cols}) values ({','.join(['%s'] * len(f))})", list(f.values()))

    async def add_tool_call(self, request_id: str, seq: int, name: str, args: Any, status: str, result: Any,
                            error: str | None, duration_ms: float) -> None:
        await self.exec(
            "insert into tool_calls(request_id,seq,name,args,status,result,error,duration_ms) values "
            "(%s,%s,%s,%s,%s,%s,%s,%s)", (request_id, seq, name, j(args), status, j(result), error, duration_ms))

    async def add_retrieval(self, request_id: str, origin: str, result: Any) -> None:
        await self.exec(
            "insert into retrievals(request_id,origin,query,mode,filters,index_version,hits,flagged,degraded) "
            "values (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (request_id, origin, result.query, result.mode, j(result.filters), result.index_version,
             j([h.trace_dict() for h in result.hits]), j(result.flagged), result.degraded))

    async def request_audit(self, request_id: str) -> dict[str, Any]:
        req = await self.one("select * from requests where id=%s", (request_id,))
        return {
            "request": json.loads(json.dumps(req, default=str)) if req else None,
            "llm_calls": await self.all(
                "select seq, attempt, model, prompt_version, params, input_tokens, output_tokens, cached_tokens, "
                "tokens_estimated, ttft_ms, duration_ms, status, error, cost_usd, cost_note, context_snapshot, "
                "output_text, tool_calls from llm_calls where request_id=%s order by id", (request_id,)),
            "tool_calls": await self.all(
                "select seq, name, args, status, result, error, duration_ms from tool_calls where request_id=%s "
                "order by id", (request_id,)),
            "retrievals": await self.all(
                "select origin, query, mode, filters, index_version, hits, flagged, degraded from retrievals "
                "where request_id=%s order by id", (request_id,)),
        }
