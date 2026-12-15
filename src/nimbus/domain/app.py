"""NimbusDesk domain HTTP service: accounts, service statuses, tickets (read + idempotent create).

Identity comes only from the bearer token (opaque test tokens from NIMBUS_TOKENS); no request
field can change user or tenant. Namespaces (X-Namespace) isolate eval/test runs and are
enabled only with ALLOW_NAMESPACES=true. Faults (/_faults) only with ALLOW_FAULTS=true.
"""


import re
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from nimbus.common.config import Settings, get_settings, parse_tokens
from nimbus.common.db import open_pool
from nimbus.domain.store import DEFAULT_NS, DomainStore, IdempotencyConflict, load_state

NS_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
KEY_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
REGIONS = ("eu", "us")


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str = Field(min_length=1, max_length=40)
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


class FaultSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["lost_write_response_once", "error_5xx", "unavailable"]
    count: int = Field(default=1, ge=0, le=100)


def public_ticket(t: dict[str, Any]) -> dict[str, Any]:
    return {k: t[k] for k in ("ticket_id", "user_id", "service_id", "subject", "description", "priority", "status",
                              "created_at")}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    tokens = parse_tokens(settings.nimbus_tokens)

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        pool = await open_pool(settings.domain_database_url)
        store = DomainStore(pool, load_state(settings.data_dir))
        await store.migrate()
        app.state.store = store
        yield
        await pool.close()

    app = FastAPI(title="NimbusDesk domain API", version="1.0.0", lifespan=lifespan)

    def store_of(request: Request) -> DomainStore:
        return request.app.state.store  # type: ignore[no-any-return]

    async def namespace(request: Request, x_namespace: Annotated[str | None, Header()] = None) -> str:
        if x_namespace is None or x_namespace == DEFAULT_NS:
            return DEFAULT_NS
        if not settings.allow_namespaces:
            raise HTTPException(400, {"error": "namespaces_disabled"})
        if not NS_RE.match(x_namespace):
            raise HTTPException(400, {"error": "bad_namespace"})
        await store_of(request).ensure_namespace(x_namespace)
        return x_namespace

    async def identity(request: Request, authorization: Annotated[str | None, Header()] = None) -> dict[str, Any]:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, {"error": "missing_token"})
        user = tokens.get(authorization.removeprefix("Bearer ").strip())
        ident = await store_of(request).identity(user) if user else None
        if not ident:
            raise HTTPException(401, {"error": "invalid_token"})
        return ident

    async def faults(request: Request, ns: Annotated[str, Depends(namespace)]) -> None:
        if ns == DEFAULT_NS or not settings.allow_faults:
            return
        st = store_of(request)
        if await st.take_fault(ns, "unavailable"):
            raise HTTPException(503, {"error": "simulated_unavailable"})
        if request.method == "GET" and await st.take_fault(ns, "error_5xx"):
            raise HTTPException(500, {"error": "simulated_5xx"})

    Ident = Annotated[dict[str, Any], Depends(identity)]
    Ns = Annotated[str, Depends(namespace)]

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        await store_of(request).known_services()
        return {"status": "ok", "service": "domain"}

    @app.get("/v1/me", dependencies=[Depends(faults)])
    async def me(ident: Ident) -> dict[str, Any]:
        return ident

    @app.get("/v1/account", dependencies=[Depends(faults)])
    async def account(request: Request, ident: Ident) -> dict[str, Any]:
        acc = await store_of(request).account(ident["tenant_id"])
        if not acc:
            raise HTTPException(404, {"error": "account_not_found"})
        return acc

    @app.get("/v1/services/{service_id}/status", dependencies=[Depends(faults)])
    async def service_status(request: Request, service_id: str, region: str, ident: Ident) -> dict[str, Any]:
        st = store_of(request)
        if service_id not in await st.known_services():
            raise HTTPException(404, {"error": "unknown_service", "allowed": sorted(await st.known_services())})
        if region not in REGIONS:
            raise HTTPException(422, {"error": "unknown_region", "allowed": list(REGIONS)})
        row = await st.service_status(service_id, region)
        if not row:
            raise HTTPException(404, {"error": "status_not_found"})
        return row

    @app.get("/v1/tickets/{ticket_id}", dependencies=[Depends(faults)])
    async def get_ticket(request: Request, ticket_id: str, ident: Ident, ns: Ns) -> dict[str, Any]:
        t = await store_of(request).ticket(ns, ticket_id)
        visible = t is not None and t["tenant_id"] == ident["tenant_id"] and (
            ident["role"] == "operator" or t["user_id"] == ident["user_id"])
        if not visible:
            # same answer for "missing" and "not yours": no enumeration of other tenants' tickets
            raise HTTPException(404, {"error": "ticket_not_found_or_forbidden"})
        return public_ticket(t)  # type: ignore[arg-type]

    @app.post("/v1/tickets", dependencies=[Depends(faults)])
    async def create_ticket(
        request: Request, body: TicketCreate, ident: Ident, ns: Ns,
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> JSONResponse:
        if not idempotency_key or not KEY_RE.match(idempotency_key):
            raise HTTPException(400, {"error": "idempotency_key_required"})
        st = store_of(request)
        if body.service_id not in await st.known_services():
            raise HTTPException(422, {"error": "unknown_service"})
        try:
            ticket, replayed = await st.create_ticket(ns, ident, idempotency_key, body.model_dump())
        except IdempotencyConflict:
            raise HTTPException(409, {"error": "idempotency_key_reused_with_different_payload"}) from None
        if not replayed and ns != DEFAULT_NS and settings.allow_faults and await st.take_fault(
                ns, "lost_write_response_once"):
            # the write is committed, but the caller does not get the answer
            return JSONResponse({"error": "simulated_lost_response"}, status_code=502)
        return JSONResponse({"ticket": public_ticket(ticket), "replayed": replayed}, status_code=200 if replayed else 201)

    @app.post("/_faults")
    async def set_fault(request: Request, body: FaultSet, ns: Ns) -> dict[str, Any]:
        if not settings.allow_faults or ns == DEFAULT_NS:
            raise HTTPException(403, {"error": "faults_disabled"})
        await store_of(request).set_fault(ns, body.kind, body.count)
        return {"namespace": ns, "kind": body.kind, "count": body.count}

    @app.get("/_admin/tickets")
    async def admin_tickets(request: Request, ns: Ns) -> dict[str, Any]:
        """Eval-only view of all tickets in an isolated namespace (never the default one)."""
        if ns == DEFAULT_NS:
            raise HTTPException(403, {"error": "admin_view_only_for_test_namespaces"})
        return {"tickets": await store_of(request).list_tickets(ns)}

    return app
