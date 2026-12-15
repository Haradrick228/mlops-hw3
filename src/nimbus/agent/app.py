"""Agent HTTP API with SSE streaming.

SSE protocol (event: name / data: JSON):
  meta      request_id, dialog_id, config_version, trace_id           (service)
  status    stage = retrieval_started | retrieval_done | tool_started | tool_done | llm_retry  (service)
  delta     {"text"} — answer text; only these count for time-to-first-text
  reset     discard the text of a failed generation attempt (never glued to the retry)
  proposal  ticket proposal awaiting a separate confirmation
  sources   cited / retrieved document ids with versions
  error     {"code","message"}
  done      final state: completed | limited | failed | cancelled, plus metrics
Request states in PG: running -> completed | limited | failed | cancelled.
Same-dialog concurrency: a second request while one is running gets 409 `dialog_busy`.
"""


import asyncio
import contextlib
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from psycopg import errors
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient

from nimbus.agent.domain_client import DomainClient, DomainError
from nimbus.agent.embeddings import make_embedder
from nimbus.agent.llm import DeepSeekProvider, FakeProvider, Provider
from nimbus.agent.memory import MemoryService
from nimbus.agent.orchestrator import RequestState, Runtime, StopRequest, run_agent
from nimbus.agent.proposals import ConfirmError, ProposalService
from nimbus.agent.rag import Identity, KnowledgeBase
from nimbus.agent.store import AppStore
from nimbus.agent.tools import TOOLS_SCHEMA_VERSION, ToolExecutor
from nimbus.common.config import AgentConfig, Settings, get_settings, load_agent_config
from nimbus.common.db import open_pool
from nimbus.common.tracing import setup_tracing

NS_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
LIMIT_REASONS = {"llm_call_limit", "tool_call_limit", "repeated_tool_calls", "input_token_budget",
                 "deadline_exceeded"}
APP_FAULTS = {"vector_store_down", "skip_vector_delete"}


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)


class MemoryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(pattern=r"^[a-z0-9_]{1,64}$")
    value: str = Field(min_length=1, max_length=1000)


class MemoryUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(min_length=1, max_length=1000)


class ConfirmIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content_hash: str = Field(min_length=8, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=64)


@dataclass
class Caller:
    ident: Identity
    token: str
    faults: set[str]


def build_runtime_parts(settings: Settings, cfg: AgentConfig, store: AppStore,
                        domain_transport: httpx.AsyncBaseTransport | None = None,
                        provider: Provider | None = None) -> tuple[Runtime, DomainClient, ProposalService]:
    qdrant = AsyncQdrantClient(url=settings.qdrant_url, timeout=5)
    embedder = make_embedder(cfg.retrieval.embedder, cfg.retrieval.embed_model, cfg.retrieval.embed_dim,
                             settings.fastembed_cache)
    kb = KnowledgeBase(store, qdrant, embedder, cfg.retrieval, settings.qdrant_prefix)
    mem = MemoryService(store, qdrant, embedder, settings.qdrant_prefix)
    domain = DomainClient(settings.domain_url, cfg.domain_api, transport=domain_transport)
    proposals = ProposalService(store, domain)
    if provider is None:
        provider = FakeProvider() if cfg.model.provider == "fake" else DeepSeekProvider(
            settings.deepseek_api_key.get_secret_value() if settings.deepseek_api_key else None, cfg.model.base_url)
    rt = Runtime(cfg=cfg, store=store, kb=kb, memory=mem, tools=ToolExecutor(kb, domain, proposals),
                 provider=provider, llm_semaphore=asyncio.Semaphore(cfg.budget.max_concurrent_llm))
    return rt, domain, proposals


def create_app(settings: Settings | None = None, cfg: AgentConfig | None = None,
               domain_transport: httpx.AsyncBaseTransport | None = None, provider: Provider | None = None) -> FastAPI:
    settings = settings or get_settings()
    cfg = cfg or load_agent_config(settings.app_config, settings.config_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        setup_tracing("nimbus-agent", settings.otlp_endpoint)
        pool = await open_pool(settings.app_database_url, max_size=20)
        store = AppStore(pool)
        await store.migrate()
        rt, domain, proposals = build_runtime_parts(settings, cfg, store, domain_transport, provider)
        await rt.kb.ensure_collection()
        await rt.memory.ensure_collection()
        app.state.rt, app.state.domain, app.state.proposals, app.state.store = rt, domain, proposals, store
        app.state.req_slots = asyncio.Semaphore(cfg.budget.max_concurrent_requests)
        app.state.tasks = {}
        app.state.ident_cache = {}
        yield
        for t in list(app.state.tasks.values()):
            t.cancel()
        await domain.aclose()
        await pool.close()

    app = FastAPI(title="NimbusDesk support agent", version="1.0.0", lifespan=lifespan)

    async def caller(request: Request, authorization: Annotated[str | None, Header()] = None,
                     x_namespace: Annotated[str | None, Header()] = None,
                     x_fault: Annotated[str | None, Header()] = None) -> Caller:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, {"error": "missing_token"})
        token = authorization.removeprefix("Bearer ").strip()
        ns = x_namespace or "default"
        if ns != "default" and (not settings.allow_namespaces or not NS_RE.match(ns)):
            raise HTTPException(400, {"error": "namespace_not_allowed"})
        faults = {f.strip() for f in (x_fault or "").split(",") if f.strip()}
        if faults and (not settings.allow_faults or ns == "default" or not faults <= APP_FAULTS):
            raise HTTPException(400, {"error": "faults_not_allowed"})
        cache = request.app.state.ident_cache
        hit = cache.get((token, ns))
        if not hit or hit[1] < time.monotonic():
            try:
                me = await request.app.state.domain.me(token, ns)
            except DomainError as e:
                raise HTTPException(401 if e.status == 401 else 503, {"error": "identity_unavailable"}) from e
            hit = (Identity(me["user_id"], me["tenant_id"], me["role"], ns), time.monotonic() + 60)
            cache[(token, ns)] = hit
        return Caller(hit[0], token, faults)

    CallerDep = Annotated[Caller, Depends(caller)]

    def rt_of(request: Request) -> Runtime:
        return request.app.state.rt  # type: ignore[no-any-return]

    async def own_dialog(request: Request, dialog_id: str, c: Caller) -> dict[str, Any]:
        try:
            uuid.UUID(dialog_id)
        except ValueError:
            raise HTTPException(404, {"error": "dialog_not_found"}) from None
        d = await rt_of(request).store.one("select * from dialogs where id=%s", (dialog_id,))
        if not d or d["user_id"] != c.ident.user_id or d["namespace"] != c.ident.namespace:
            raise HTTPException(404, {"error": "dialog_not_found"})
        return d

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": "agent", "config_version": cfg.config_version}

    @app.get("/health/deps")
    async def health_deps(request: Request) -> JSONResponse:
        rt = rt_of(request)
        out: dict[str, Any] = {}
        try:
            await rt.store.one("select 1")
            out["postgres"] = {"status": "ok"}
        except Exception as e:
            out["postgres"] = {"status": "error", "detail": type(e).__name__}
        try:
            cols = await rt.kb.qdrant.get_collections()
            out["qdrant"] = {"status": "ok", "collections": sorted(c.name for c in cols.collections)}
        except Exception as e:
            out["qdrant"] = {"status": "error", "detail": type(e).__name__}
        async with httpx.AsyncClient(timeout=5, transport=domain_transport) as h:
            try:
                r = await h.get(f"{settings.domain_url}/health")
                out["domain_api"] = {"status": "ok" if r.status_code == 200 else "error"}
            except httpx.HTTPError as e:
                out["domain_api"] = {"status": "error", "detail": type(e).__name__}
        if settings.otlp_endpoint:
            async with httpx.AsyncClient(timeout=5) as h:
                try:
                    r = await h.get(settings.jaeger_query_url + "/api/services")
                    out["tracing_jaeger"] = {"status": "ok" if r.status_code == 200 else "error"}
                except httpx.HTTPError as e:
                    out["tracing_jaeger"] = {"status": "error", "detail": type(e).__name__}
        required_ok = all(v["status"] == "ok" for v in out.values())
        out["llm"] = {"provider": rt.provider.name, "model": cfg.model.name, **(await rt.provider.health())}
        out["index_version"] = await rt.kb.current_index_version()
        out["status"] = "ok" if required_ok else "degraded"
        return JSONResponse(out, status_code=200 if required_ok else 503)

    @app.get("/v1/version")
    async def version(request: Request) -> dict[str, Any]:
        return {"config_name": cfg.config_name, "config_version": cfg.config_version,
                "prompt_version": cfg.prompt_version, "model": cfg.model.name, "provider": cfg.model.provider,
                "retrieval_mode": cfg.retrieval.mode, "tools_schema": TOOLS_SCHEMA_VERSION,
                "index_version": await rt_of(request).kb.current_index_version(),
                "git_commit": os.environ.get("GIT_COMMIT", "unknown")}

    @app.post("/v1/dialogs", status_code=201)
    async def new_dialog(request: Request, c: CallerDep) -> dict[str, Any]:
        did = str(uuid.uuid4())
        await rt_of(request).store.exec("insert into dialogs(id,namespace,user_id,tenant_id) values (%s,%s,%s,%s)",
                                        (did, c.ident.namespace, c.ident.user_id, c.ident.tenant_id))
        return {"dialog_id": did}

    @app.get("/v1/dialogs")
    async def list_dialogs(request: Request, c: CallerDep) -> dict[str, Any]:
        return {"dialogs": await rt_of(request).store.all(
            "select id::text, created_at::text from dialogs where user_id=%s and namespace=%s order by created_at",
            (c.ident.user_id, c.ident.namespace))}

    @app.get("/v1/dialogs/{dialog_id}/messages")
    async def dialog_messages(request: Request, dialog_id: str, c: CallerDep) -> dict[str, Any]:
        await own_dialog(request, dialog_id, c)
        return {"messages": await rt_of(request).store.all(
            "select m.role, m.content, m.sources, m.request_id::text, r.config_version from messages m "
            "left join requests r on r.id=m.request_id where m.dialog_id=%s order by m.id", (dialog_id,))}

    @app.get("/v1/dialogs/{dialog_id}/proposals")
    async def dialog_proposals(request: Request, dialog_id: str, c: CallerDep) -> dict[str, Any]:
        await own_dialog(request, dialog_id, c)
        return {"proposals": await request.app.state.proposals.list_for_dialog(c.ident, dialog_id)}

    @app.post("/v1/proposals/{proposal_id}/confirm")
    async def confirm(request: Request, proposal_id: str, body: ConfirmIn, c: CallerDep) -> JSONResponse:
        try:
            res = await request.app.state.proposals.confirm(c.ident, c.token, proposal_id, body.content_hash,
                                                            body.idempotency_key)
        except ConfirmError as e:
            return JSONResponse({"error": e.code, **e.extra}, status_code=e.status)
        return JSONResponse(res, status_code=200)

    # ---------------------------------------------------------------- memory
    @app.get("/v1/memory")
    async def memory_list(request: Request, c: CallerDep) -> dict[str, Any]:
        return {"facts": await rt_of(request).memory.list(c.ident)}

    @app.post("/v1/memory", status_code=201)
    async def memory_add(request: Request, body: MemoryIn, c: CallerDep) -> dict[str, Any]:
        return {"fact": await rt_of(request).memory.remember(c.ident, body.key, body.value)}

    @app.put("/v1/memory/{key}")
    async def memory_update(request: Request, key: str, body: MemoryUpdate, c: CallerDep) -> dict[str, Any]:
        row = await rt_of(request).memory.update(c.ident, key, body.value)
        if not row:
            raise HTTPException(404, {"error": "memory_fact_not_found"})
        return {"fact": row}

    @app.delete("/v1/memory/{key}")
    async def memory_delete(request: Request, key: str, c: CallerDep) -> dict[str, Any]:
        row = await rt_of(request).memory.delete(c.ident, key, skip_vector_delete="skip_vector_delete" in c.faults)
        if not row:
            raise HTTPException(404, {"error": "memory_fact_not_found"})
        return {"deleted": row}

    # ---------------------------------------------------------------- requests
    @app.get("/v1/requests/{request_id}")
    async def get_request(request: Request, request_id: str, c: CallerDep) -> dict[str, Any]:
        audit = await _own_request_audit(request, request_id, c)
        return {"request": audit["request"]}

    @app.get("/v1/requests/{request_id}/audit")
    async def get_request_audit(request: Request, request_id: str, c: CallerDep) -> JSONResponse:
        return JSONResponse(json.loads(json.dumps(await _own_request_audit(request, request_id, c), default=str)))

    async def _own_request_audit(request: Request, request_id: str, c: Caller) -> dict[str, Any]:
        try:
            uuid.UUID(request_id)
        except ValueError:
            raise HTTPException(404, {"error": "request_not_found"}) from None
        audit = await rt_of(request).store.request_audit(request_id)
        r = audit["request"]
        if not r or r["user_id"] != c.ident.user_id or r["namespace"] != c.ident.namespace:
            raise HTTPException(404, {"error": "request_not_found"})
        return audit

    @app.post("/v1/requests/{request_id}/cancel")
    async def cancel_request(request: Request, request_id: str, c: CallerDep) -> dict[str, Any]:
        await _own_request_audit(request, request_id, c)
        task = request.app.state.tasks.get(request_id)
        if task and not task.done():
            task.cancel()
            return {"cancelled": True}
        return {"cancelled": False}

    @app.post("/v1/dialogs/{dialog_id}/messages")
    async def post_message(request: Request, dialog_id: str, body: MessageIn, c: CallerDep,
                           idempotency_key: Annotated[str | None, Header()] = None) -> Any:
        rt = rt_of(request)
        accepted = time.perf_counter()
        await own_dialog(request, dialog_id, c)
        if len(body.text) > cfg.budget.max_user_message_chars:
            raise HTTPException(413, {"error": "message_too_long", "max_chars": cfg.budget.max_user_message_chars})
        if idempotency_key is not None and not KEY_RE.match(idempotency_key):
            raise HTTPException(400, {"error": "bad_idempotency_key"})
        body_hash = hashlib.sha256(body.text.encode()).hexdigest()
        if idempotency_key:
            prev = await rt.store.one(
                "select * from requests where namespace=%s and user_id=%s and dialog_id=%s and idempotency_key=%s "
                "order by started_at desc limit 1", (c.ident.namespace, c.ident.user_id, dialog_id, idempotency_key))
            if prev:
                if prev["body_hash"] != body_hash:
                    raise HTTPException(409, {"error": "idempotency_key_reused_with_different_message"})
                if prev["status"] == "running":
                    raise HTTPException(409, {"error": "request_in_progress", "request_id": str(prev["id"])})
                if prev["status"] == "completed":
                    return StreamingResponse(_replay(prev), media_type="text/event-stream")
                # failed / cancelled / limited: a NEW generation starts from scratch (partial text is not reused)
        slots: asyncio.Semaphore = request.app.state.req_slots
        try:
            await asyncio.wait_for(slots.acquire(), timeout=cfg.budget.queue_timeout_s)
        except TimeoutError:
            return JSONResponse({"error": "overloaded"}, status_code=503, headers={"Retry-After": "5"})
        request_id = str(uuid.uuid4())
        try:
            await rt.store.exec(
                "insert into requests(id,dialog_id,namespace,user_id,idempotency_key,body_hash,status,config_name,"
                "config_version,prompt_version,model) values (%s,%s,%s,%s,%s,%s,'running',%s,%s,%s,%s)",
                (request_id, dialog_id, c.ident.namespace, c.ident.user_id, idempotency_key, body_hash,
                 cfg.config_name, cfg.config_version, cfg.prompt_version, cfg.model.name))
        except errors.UniqueViolation:
            slots.release()
            raise HTTPException(409, {"error": "dialog_busy",
                                      "policy": "one running request per dialog; retry after it finishes"}) from None
        loop = asyncio.get_running_loop()
        st = RequestState(request_id=request_id, dialog_id=dialog_id, ident=c.ident, token=c.token,
                          accepted_at=accepted, deadline=loop.time() + cfg.budget.deadline_s, faults=c.faults)
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def emit(ev: dict[str, Any]) -> None:
            await queue.put(ev)

        async def worker() -> None:
            status, reason, err = "failed", None, None
            try:
                status = await run_agent(rt, st, body.text, emit)
            except StopRequest as e:
                status = "limited" if e.reason in LIMIT_REASONS else "failed"
                reason, err = e.reason, e.message
                await emit({"event": "error", "data": {"code": e.reason, "message": e.message}})
            except asyncio.CancelledError:
                status, reason = "cancelled", "cancelled"
                await asyncio.shield(_finish(rt, st, status, reason, None))
                queue.put_nowait({"event": "done", "data": {"request_id": request_id, "status": status,
                                                            "stop_reason": reason, **_metrics(st, accepted)}})
                queue.put_nowait(None)
                raise
            except Exception as e:  # unexpected: controlled failure, details in trace/logs
                reason, err = "internal_error", type(e).__name__
                await emit({"event": "error", "data": {"code": "internal_error", "message": "Внутренняя ошибка."}})
            finally:
                slots.release()
                request.app.state.tasks.pop(request_id, None)
            await _finish(rt, st, status, reason, err)
            await emit({"event": "done", "data": {"request_id": request_id, "status": status, "stop_reason": reason,
                                                  **_metrics(st, accepted)}})
            await queue.put(None)

        task = asyncio.create_task(worker())
        request.app.state.tasks[request_id] = task

        async def stream() -> AsyncIterator[str]:
            try:
                while True:
                    ev = await queue.get()
                    if ev is None:
                        break
                    yield _sse(ev)
            finally:  # client went away: stop the agent loop, mark the request cancelled
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"X-Request-Id": request_id, "Cache-Control": "no-cache"})

    return app


def _metrics(st: RequestState, accepted: float) -> dict[str, Any]:
    return {"first_text_ms": st.first_text_ms, "duration_ms": (time.perf_counter() - accepted) * 1000,
            "llm_calls": st.llm_calls, "tool_calls": st.tool_calls, "retries": st.retries,
            "input_tokens": st.input_tokens, "output_tokens": st.output_tokens, "cost_usd": round(st.cost, 8),
            "cost_estimated": st.cost_estimated}


async def _finish(rt: Runtime, st: RequestState, status: str, reason: str | None, err: str | None) -> None:
    m = _metrics(st, st.accepted_at)
    await rt.store.exec(
        "update requests set status=%s, stop_reason=%s, error=%s, finished_at=now(), first_text_ms=%s, duration_ms=%s,"
        " llm_calls=%s, tool_calls=%s, retries=%s, input_tokens=%s, output_tokens=%s, cost_usd=%s, cost_estimated=%s,"
        " index_version=%s, partial_text=%s, final_text=%s where id=%s and status='running'",
        (status, reason, err, m["first_text_ms"], m["duration_ms"], st.llm_calls, st.tool_calls, st.retries,
         st.input_tokens, st.output_tokens, st.cost, st.cost_estimated, st.index_version,
         None if status == "completed" else st.partial_text, st.final_text if status == "completed" else None,
         st.request_id))


def _sse(ev: dict[str, Any]) -> str:
    return f"event: {ev['event']}\ndata: {json.dumps(ev['data'], ensure_ascii=False, default=str)}\n\n"


async def _replay(prev: dict[str, Any]) -> AsyncIterator[str]:
    rid = str(prev["id"])
    yield _sse({"event": "meta", "data": {"request_id": rid, "replayed": True,
                                          "config_version": prev["config_version"]}})
    yield _sse({"event": "delta", "data": {"text": prev["final_text"] or ""}})
    yield _sse({"event": "done", "data": {"request_id": rid, "status": "completed", "replayed": True}})
