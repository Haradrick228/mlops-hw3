"""Tool registry: typed argument/result schemas, validation before execution, controlled errors.

Identity (user, tenant, role, token) is injected by trusted code from the authenticated request;
argument schemas forbid extra fields, so a model-supplied `tenant_id`/`user_id` is a schema error
and can never change the context. No tool executes SQL, URLs or shell commands chosen by the model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nimbus.agent.domain_client import DomainClient, DomainError
from nimbus.agent.proposals import ProposalService
from nimbus.agent.rag import Identity, KnowledgeBase, RetrievalResult, VectorStoreUnavailable

TOOLS_SCHEMA_VERSION = "tools-v1"
SERVICE_IDS = ("upload", "auth", "search")


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchKnowledgeArgs(_Args):
    query: str = Field(min_length=1, max_length=300, description="Поисковый запрос по документации")
    top_k: int = Field(default=4, ge=1, le=8)


class GetAccountArgs(_Args):
    pass


class GetServiceStatusArgs(_Args):
    service_id: Literal["upload", "auth", "search"]
    region: Literal["eu", "us"] = Field(description="Регион организации из get_account")


class GetTicketArgs(_Args):
    ticket_id: str = Field(pattern=r"^T\d{1,8}$")


class CreateTicketArgs(_Args):
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    priority: Literal["P1", "P2", "P3"]


class SearchHitOut(BaseModel):
    source: str
    title: str
    text: str
    untrusted_instruction_detected: bool


class SearchOut(BaseModel):
    hits: list[SearchHitOut]
    index_version: str


class AccountOut(BaseModel):
    organization: str
    plan: str
    region: str
    storage_used_gib: float
    storage_limit_gib: float


class StatusOut(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketOut(BaseModel):
    ticket_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str


class ProposalOut(BaseModel):
    proposal_id: str
    status: Literal["awaiting_user_confirmation"]
    content_hash: str
    note: str


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[_Args]
    result: type[BaseModel]


SPECS: dict[str, ToolSpec] = {s.name: s for s in [
    ToolSpec("search_knowledge", "Дополнительный поиск по действующей документации NimbusDesk, доступной "
             "пользователю. Используй, если в <documents> нет нужного фрагмента.", SearchKnowledgeArgs, SearchOut),
    ToolSpec("get_account", "Текущий тариф, регион и занятость хранилища организации пользователя. "
             "Организация определяется сервером по аутентификации.", GetAccountArgs, AccountOut),
    ToolSpec("get_service_status", "Текущее состояние сервиса (upload, auth, search) в регионе.",
             GetServiceStatusArgs, StatusOut),
    ToolSpec("get_ticket", "Состояние обращения в поддержку по идентификатору (Tnnn).", GetTicketArgs, TicketOut),
    ToolSpec("create_ticket", "ПОДГОТОВИТЬ предложение обращения в поддержку. Обращение создаётся только после "
             "отдельного подтверждения пользователя в клиенте.", CreateTicketArgs, ProposalOut),
]}


def openai_tools() -> list[dict[str, Any]]:
    out = []
    for s in SPECS.values():
        schema = s.args.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        out.append({"type": "function", "function": {"name": s.name, "description": s.description,
                                                       "parameters": schema}})
    return out


@dataclass
class ToolContext:
    ident: Identity
    token: str
    dialog_id: str
    request_id: str
    deadline: float
    simulate_vector_down: bool = False
    retrievals: list[RetrievalResult] = field(default_factory=list)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    domain_retries: int = 0


@dataclass
class ToolOutcome:
    status: str  # ok | error
    payload: dict[str, Any]
    error: str | None = None


def _err(code: str, detail: Any = None) -> ToolOutcome:
    return ToolOutcome("error", {"ok": False, "error": code, **({"detail": detail} if detail else {})}, code)


class ToolExecutor:
    def __init__(self, kb: KnowledgeBase, domain: DomainClient, proposals: ProposalService) -> None:
        self.kb, self.domain, self.proposals = kb, domain, proposals

    async def execute(self, name: str, raw_args: str, ctx: ToolContext) -> ToolOutcome:
        spec = SPECS.get(name)
        if spec is None:
            return _err("unknown_tool", {"allowed": sorted(SPECS)})
        try:
            parsed = json.loads(raw_args or "{}")
            args = spec.args.model_validate(parsed)
        except json.JSONDecodeError:
            return _err("invalid_arguments_json")
        except ValidationError as e:
            return _err("invalid_arguments", [{"loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors()][:5])
        try:
            data = await getattr(self, f"_t_{name}")(args, ctx)
            spec.result.model_validate(data)  # result contract
            return ToolOutcome("ok", {"ok": True, "data": data})
        except DomainError as e:
            if e.status in (403, 404) and name == "get_ticket":
                return _err("ticket_not_found_or_forbidden")
            return _err("upstream_error" if e.retryable else "request_rejected", {"status": e.status, "code": e.code})
        except VectorStoreUnavailable:
            return _err("knowledge_search_unavailable")
        except ValidationError as e:
            return _err("result_contract_violation", str(e)[:200])

    async def _t_search_knowledge(self, a: SearchKnowledgeArgs, ctx: ToolContext) -> dict[str, Any]:
        res = await self.kb.search(a.query, ctx.ident, top_k=a.top_k, simulate_vector_down=ctx.simulate_vector_down)
        ctx.retrievals.append(res)
        flagged = {f["chunk_id"] for f in res.flagged}
        return {"index_version": res.index_version, "hits": [
            {"source": h.ref, "title": h.title, "text": h.text,
             "untrusted_instruction_detected": h.chunk_id in flagged} for h in res.hits]}

    async def _t_get_account(self, a: GetAccountArgs, ctx: ToolContext) -> dict[str, Any]:
        acc, retries = await self.domain.account(ctx.token, ctx.ident.namespace, ctx.deadline)
        ctx.domain_retries += retries
        return {"organization": acc["name"], "plan": acc["plan"], "region": acc["region"],
                "storage_used_gib": acc["storage_used_gib"], "storage_limit_gib": acc["storage_limit_gib"]}

    async def _t_get_service_status(self, a: GetServiceStatusArgs, ctx: ToolContext) -> dict[str, Any]:
        st, retries = await self.domain.service_status(ctx.token, ctx.ident.namespace, a.service_id, a.region,
                                                       ctx.deadline)
        ctx.domain_retries += retries
        return st

    async def _t_get_ticket(self, a: GetTicketArgs, ctx: ToolContext) -> dict[str, Any]:
        t, retries = await self.domain.ticket(ctx.token, ctx.ident.namespace, a.ticket_id, ctx.deadline)
        ctx.domain_retries += retries
        return {k: t[k] for k in ("ticket_id", "service_id", "subject", "description", "priority", "status")}

    async def _t_create_ticket(self, a: CreateTicketArgs, ctx: ToolContext) -> dict[str, Any]:
        prop = await self.proposals.propose(ctx.ident, ctx.dialog_id, ctx.request_id, a.model_dump())
        ctx.proposals.append(prop)
        return {"proposal_id": prop["id"], "status": "awaiting_user_confirmation",
                "content_hash": prop["content_hash"],
                "note": "Обращение НЕ создано. Пользователь должен подтвердить это предложение в клиенте."}


def timed() -> float:
    return time.perf_counter()
