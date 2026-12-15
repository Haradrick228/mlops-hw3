"""Test stack: real Postgres + Qdrant (separate test databases / `test_` collections), in-process
domain service and agent app over ASGI, fake LLM provider and hashing embedder. No paid calls."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from nimbus.agent.app import create_app
from nimbus.agent.llm import FakeProvider, FaultPlan
from nimbus.client import AgentClient
from nimbus.common.config import REPO_ROOT, AgentConfig, Settings, load_agent_config
from nimbus.common.db import ensure_database
from nimbus.domain.app import create_app as create_domain_app

if sys.platform == "win32":  # psycopg async needs a selector loop on Windows hosts
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

TOKENS = {u: f"tok-{u}-test-0000000000" for u in ("alice", "anton", "olga", "boris")}
PG = os.environ.get("PG_ADMIN_URL", "postgresql://nimbus:nimbus@localhost:28432/postgres")


def settings() -> Settings:
    base = PG.rsplit("/", 1)[0]
    return Settings(
        app_database_url=os.environ.get("APP_DATABASE_URL", f"{base}/nimbus_test_app"),
        domain_database_url=os.environ.get("DOMAIN_DATABASE_URL", f"{base}/nimbus_test_domain"),
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:28633"), qdrant_prefix="test_",
        domain_url="http://domain", nimbus_tokens=",".join(f"{u}:{t}" for u, t in TOKENS.items()),
        allow_namespaces=True, allow_faults=True, otlp_endpoint="", deepseek_api_key=None)


def make_config(name: str = "baseline", **over: Any) -> AgentConfig:
    base = {"model__provider": "fake", "retrieval__embedder": "hashing", "model__backoff_base_s": 0.01,
            "memory__min_score": -1.0}
    base.update(over)
    return load_agent_config(name, **base)


@dataclass
class Stack:
    settings: Settings
    cfg: AgentConfig
    plan: FaultPlan
    provider: FakeProvider
    app: Any
    domain_app: Any
    transport: httpx.ASGITransport
    domain_transport: httpx.ASGITransport
    ns: str

    def client(self, user: str, ns: str | None = None) -> AgentClient:
        return AgentClient("http://agent", TOKENS[user], ns or self.ns, transport=self.transport)

    async def domain(self, method: str, path: str, user: str = "alice", **kw: Any) -> httpx.Response:
        async with httpx.AsyncClient(base_url="http://domain", transport=self.domain_transport) as h:
            return await h.request(method, path, headers={"Authorization": f"Bearer {TOKENS[user]}",
                                                          "X-Namespace": self.ns, **kw.pop("headers", {})}, **kw)

    async def tickets(self) -> list[dict[str, Any]]:
        return (await self.domain("GET", "/_admin/tickets")).json()["tickets"]


_dbs_ready = False
_kb_ready = False


async def _prepare(s: Settings) -> None:
    global _dbs_ready
    if not _dbs_ready:
        for url in (s.app_database_url, s.domain_database_url):
            await ensure_database(PG, url.rsplit("/", 1)[1])
        _dbs_ready = True


async def start_stack(stack_ctx: AsyncExitStack, cfg: AgentConfig | None = None,
                      chunk_delay_s: float = 0.0) -> Stack:
    s = settings()
    await _prepare(s)
    cfg = cfg or make_config()
    domain_app = create_domain_app(s)
    await stack_ctx.enter_async_context(domain_app.router.lifespan_context(domain_app))
    await domain_app.state.store.seed()
    dtransport = httpx.ASGITransport(app=domain_app)
    plan = FaultPlan()
    provider = FakeProvider(plan, chunk_delay_s=chunk_delay_s)
    app = create_app(s, cfg, domain_transport=dtransport, provider=provider)
    await stack_ctx.enter_async_context(app.router.lifespan_context(app))
    docs = [json.loads(x) for x in (REPO_ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()]
    global _kb_ready
    if not _kb_ready:  # the corpus is indexed once per test session (ingest itself is idempotent)
        await app.state.rt.kb.ingest(docs)
        _kb_ready = True
    return Stack(s, cfg, plan, provider, app, domain_app, httpx.ASGITransport(app=app), dtransport,
                 f"t-{uuid.uuid4().hex[:12]}")


@pytest.fixture
async def stack():
    async with AsyncExitStack() as ctx:
        yield await start_stack(ctx)


@pytest.fixture
async def slow_stack():
    async with AsyncExitStack() as ctx:
        yield await start_stack(ctx, chunk_delay_s=0.05)
