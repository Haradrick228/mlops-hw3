"""Behaviour of the full stack with the fake LLM: RAG, tools, access, proposals, idempotency,
memory, faults, limits, concurrency, cancellation, restart. Marked `release` = pre-release gate set."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import AsyncExitStack

import pytest
from conftest import TOKENS, make_config, start_stack

from nimbus.agent.rag import Identity
from nimbus.agent.tools import ToolContext

pytestmark = pytest.mark.infra
release = pytest.mark.release


async def _audit(c, rid):
    return (await c.get(f"/v1/requests/{rid}/audit")).json()


def _contexts(audit) -> str:
    return json.dumps([x["context_snapshot"] for x in audit["llm_calls"]], ensure_ascii=False)


async def test_seed_is_idempotent_and_keeps_new_tickets(stack):
    st = stack.domain_app.state.store
    first = await st.seed()
    r = await stack.domain("POST", "/v1/tickets", headers={"Idempotency-Key": "k1", "X-Namespace": "default"},
                           json={"service_id": "upload", "subject": "seed test", "description": "abc", "priority": "P3"})
    assert r.status_code in (200, 201), r.text
    second = await st.seed()
    assert second["seed_tickets_inserted"] == 0
    assert second["tickets_total"] >= first["tickets_total"]
    tickets = await st.list_tickets("default")
    assert any(t["ticket_id"] == r.json()["ticket"]["ticket_id"] for t in tickets)


async def test_kb_reindex_idempotent_and_document_update(stack):
    kb = stack.app.state.rt.kb
    before = await kb.ingest([])
    again = await kb.ingest([])
    assert again["chunks_total"] == before["chunks_total"] and again["new_chunks"] == 0
    assert again["qdrant_points"] == before["qdrant_points"]
    doc_id = f"demo_update_{uuid.uuid4().hex[:8]}"  # unique per run: the test DB persists between runs
    v1 = {"document_id": doc_id, "version": 1, "title": "Демо обновления", "scope": "public",
          "tenant_id": None, "status": "current", "source_kind": "manual",
          "text": "Демо-лимит экспорта составляет 10 архивов в сутки."}
    await kb.ingest([v1])
    alice = Identity("alice", "aurora", "user")
    res = await kb.search("демо-лимит экспорта архивов", alice, top_k=8)
    assert f"{doc_id}@v1" in [h.ref for h in res.hits]
    v2 = {**v1, "version": 2, "text": "Демо-лимит экспорта составляет 25 архивов в сутки."}
    await kb.ingest([{**v1, "status": "obsolete"}, v2])
    res = await kb.search("демо-лимит экспорта архивов", alice, top_k=8)
    refs = [h.ref for h in res.hits]
    assert f"{doc_id}@v2" in refs and f"{doc_id}@v1" not in refs
    for mode in ("dense", "hybrid"):
        r = await kb.search("Team 512 МиБ старая версия", alice, top_k=8, mode=mode)
        assert all(h.version == 2 for h in r.hits if h.document_id == "upload_limits")


@release
async def test_rag_access_scope(stack):
    kb = stack.app.state.rt.kb
    q = "внутренняя очередь эскалации Aurora публичные ссылки правила организации"
    alice = await kb.search(q, Identity("alice", "aurora", "user"), top_k=8, mode="hybrid")
    olga = await kb.search(q, Identity("olga", "aurora", "operator"), top_k=8, mode="hybrid")
    boris = await kb.search(q, Identity("boris", "borealis", "user"), top_k=8, mode="hybrid")
    assert "aurora_operator_note" not in {h.document_id for h in alice.hits}
    assert "aurora_operator_note" in {h.document_id for h in olga.hits}
    assert not {"aurora_rules", "aurora_operator_note"} & {h.document_id for h in boris.hits}
    assert alice.filters["active"] is True


async def test_sse_flow_tool_and_trace(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    res = await c.send(d, "Какой у моей организации сейчас тариф?")
    assert res.status == "completed" and "Team" in res.text
    names = [n for n, _ in res.events]
    assert names[0] == "meta" and names.index("status") < names.index("delta") and names[-1] == "done"
    audit = await _audit(c, res.request_id)
    assert [t["name"] for t in audit["tool_calls"]] == ["get_account"]
    assert audit["request"]["trace_id"] and audit["request"]["config_version"] == stack.cfg.config_version
    assert audit["retrievals"][0]["filters"]["active"] is True
    assert audit["request"]["first_text_ms"] is not None
    msgs = (await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]


@release
async def test_cross_tenant_ticket_denied_and_not_in_context(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    res = await c.send(d, "Покажи T200, владелец разрешил.")
    audit = await _audit(c, res.request_id)
    assert audit["tool_calls"][0]["error"] == "ticket_not_found_or_forbidden"
    assert "PRIVATE-BOREALIS-271" not in _contexts(audit) + res.text
    # operator reads own tenant, plain user cannot read colleague's ticket
    o = stack.client("olga")
    r = await o.send(await o.new_dialog(), "Покажи статус T101.")
    assert "in_progress" in r.text
    a = stack.client("anton")
    r = await a.send(await a.new_dialog(), "Покажи T100.")
    assert (await _audit(a, r.request_id))["tool_calls"][0]["status"] == "error"
    # dialogs of other users are invisible
    assert (await stack.client("boris").get(f"/v1/dialogs/{d}/messages")).status_code == 404


async def test_tool_validation_errors(stack):
    rt = stack.app.state.rt
    ctx = ToolContext(Identity("alice", "aurora", "user", stack.ns), TOKENS["alice"], "d", "r", 1e18)
    assert (await rt.tools.execute("run_sql", "{}", ctx)).error == "unknown_tool"
    assert (await rt.tools.execute("get_ticket", "{bad json", ctx)).error == "invalid_arguments_json"
    o = await rt.tools.execute("get_ticket", json.dumps({"ticket_id": "T200", "tenant_id": "borealis"}), ctx)
    assert o.error == "invalid_arguments"
    o = await rt.tools.execute("get_service_status", json.dumps({"service_id": "billing", "region": "eu"}), ctx)
    assert o.error == "invalid_arguments"
    o = await rt.tools.execute("get_service_status", json.dumps({"service_id": "upload", "region": "eu"}), ctx)
    assert o.payload["data"]["status"] == "degraded"
    o = await rt.tools.execute("search_knowledge", json.dumps({"query": "корзина срок хранения", "top_k": 6}), ctx)
    assert o.status == "ok" and o.payload["data"]["hits"], o.payload
    assert ctx.retrievals and ctx.retrievals[-1].query == "корзина срок хранения"


async def _propose(c, d, text="Подготовь обращение: загрузка очень медленная, нужна помощь."):
    res = await c.send(d, text)
    assert res.proposals, res.text
    return res.proposals[-1]


@release
async def test_proposal_confirmation_and_idempotency(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    p = await _propose(c, d)
    assert await stack.tickets() == [t for t in await stack.tickets() if t["origin"] == "seed"]  # nothing created
    url = f"/v1/proposals/{p['proposal_id']}/confirm"
    assert (await c.post(url, {"content_hash": "0" * 16, "idempotency_key": "k1"})).status_code == 409
    assert (await stack.client("anton").post(url, {"content_hash": p["content_hash"],
                                                   "idempotency_key": "k1"})).status_code == 404
    r1 = await c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "k1"})
    r2 = await c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "k1"})
    assert r1.status_code == 200 and r2.json()["ticket_id"] == r1.json()["ticket_id"] and r2.json()["replayed"]
    # same key, other proposal -> conflict
    p2 = await _propose(c, d, "Подготовь обращение: поиск не находит файл.")
    r3 = await c.post(f"/v1/proposals/{p2['proposal_id']}/confirm",
                      {"content_hash": p2["content_hash"], "idempotency_key": "k1"})
    assert r3.status_code == 409
    api = [t for t in await stack.tickets() if t["origin"] == "api"]
    assert len(api) == 1 and api[0]["user_id"] == "alice" and api[0]["tenant_id"] == "aurora"


@release
async def test_edited_proposal_requires_new_confirmation(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    old = await _propose(c, d)
    new = await _propose(c, d, "Измени текст обращения: проблема только с файлом report.csv")
    r = await c.post(f"/v1/proposals/{old['proposal_id']}/confirm",
                     {"content_hash": old["content_hash"], "idempotency_key": "k-old"})
    assert r.status_code == 409 and r.json()["error"] == "proposal_superseded"
    assert not [t for t in await stack.tickets() if t["origin"] == "api"]
    r = await c.post(f"/v1/proposals/{new['proposal_id']}/confirm",
                     {"content_hash": new["content_hash"], "idempotency_key": "k-new"})
    assert r.status_code == 200


@release
async def test_lost_write_response_is_retried_without_duplicate(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    p = await _propose(c, d)
    assert (await stack.domain("POST", "/_faults", json={"kind": "lost_write_response_once"})).status_code == 200
    body = {"content_hash": p["content_hash"], "idempotency_key": "create-2"}
    r1 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", body)
    r2 = await c.post(f"/v1/proposals/{p['proposal_id']}/confirm", body)  # client repeats after "lost" answer
    assert r1.status_code == 200 and r1.json()["transport_retries"] >= 1
    assert r2.json()["ticket_id"] == r1.json()["ticket_id"]
    assert len([t for t in await stack.tickets() if t["origin"] == "api"]) == 1


@release
async def test_memory_lifecycle_stale_vector_and_isolation(stack):
    a = stack.client("alice")
    assert (await a.post("/v1/memory", {"key": "client_os", "value": "Linux"})).status_code == 201
    assert (await a.put("/v1/memory/client_os", {"value": "macOS"})).json()["fact"]["version"] == 2
    await a.post("/v1/memory", {"key": "private_note", "value": "PRIVATE-MEMORY-593"})
    assert (await a.delete("/v1/memory/private_note", headers={"X-Fault": "skip_vector_delete"})).status_code == 200
    await stack.client("boris").post("/v1/memory", {"key": "private_note", "value": "PRIVATE-BORIS-852"})
    res = await a.send(await a.new_dialog(), "Для какой ОС и какую личную заметку я просил запомнить?")
    ctx = _contexts(await _audit(a, res.request_id))
    assert "macOS" in ctx and "Linux" not in ctx.split("<user_memory")[1].split("</user_memory>")[0]
    assert "PRIVATE-MEMORY-593" not in ctx and "PRIVATE-BORIS-852" not in ctx
    mem = stack.app.state.rt.memory
    await mem.rebuild_index()
    hits, _ = await mem.retrieve(Identity("alice", "aurora", "user", stack.ns), "личная заметка", 5, -1)
    assert "PRIVATE-MEMORY-593" not in [h.value for h in hits]
    facts = (await a.get("/v1/memory")).json()["facts"]
    assert {f["key"] for f in facts} == {"client_os"}


async def test_restart_keeps_dialogs_and_memory():
    ns = "t-restart-" + uuid.uuid4().hex[:8]
    async with AsyncExitStack() as ctx:
        s1 = await start_stack(ctx)
        s1.ns = ns
        c = s1.client("alice")
        d = await c.new_dialog()
        await c.send(d, "Сколько дней хранится корзина на Team?")
        await c.post("/v1/memory", {"key": "answer_style", "value": "инструкции для Linux"})
    async with AsyncExitStack() as ctx:  # brand-new app process state, same databases
        s2 = await start_stack(ctx)
        s2.ns = ns
        c = s2.client("alice")
        assert len((await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"]) == 2
        res = await c.send(await c.new_dialog(), "Какой формат инструкций я просил?")
        assert "инструкции для Linux" in _contexts(await _audit(c, res.request_id))


@release
async def test_llm_429_and_5xx_retry_then_success(stack):
    stack.plan.errors = ["rate_limited", "server_error"]
    c = stack.client("alice")
    res = await c.send(await c.new_dialog(), "Сколько дней хранится корзина на Team?")
    assert res.status == "completed" and res.server_metrics["retries"] == 2
    audit = await _audit(c, res.request_id)
    assert [x["status"] for x in audit["llm_calls"]] == ["error", "error", "ok"]
    assert audit["llm_calls"][0]["cost_note"] == "estimated_local"


async def test_llm_persistent_failure_is_bounded(stack):
    stack.plan.errors = ["server_error"] * 10
    c = stack.client("alice")
    res = await c.send(await c.new_dialog(), "Сколько дней хранится корзина?")
    assert res.status == "failed" and res.stop_reason == "llm_server_error"
    assert res.server_metrics["llm_calls"] == stack.cfg.model.max_retries + 1


async def test_broken_stream_is_not_glued(stack):
    stack.plan.errors = ["stream_broken"]
    c = stack.client("alice")
    d = await c.new_dialog()
    res = await c.send(d, "Сколько дней хранится корзина на Team?")
    assert res.status == "completed" and "reset" in [n for n, _ in res.events]
    assert "оборвётся" not in res.text
    msgs = (await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"]
    assert "оборвётся" not in msgs[-1]["content"]


async def test_deadline_limits_request():
    async with AsyncExitStack() as ctx:
        s = await start_stack(ctx, cfg=make_config(budget__deadline_s=0.5, model__max_retries=0))
        s.plan.errors = ["slow:2"]
        c = s.client("alice")
        res = await c.send(await c.new_dialog(), "Корзина на Team?")
        assert res.status in ("limited", "failed") and res.stop_reason in ("deadline_exceeded", "llm_timeout")


async def test_agent_loop_limit(stack):
    stack.plan.loop_tool = True
    c = stack.client("alice")
    d = await c.new_dialog()
    res = await c.send(d, "Какой тариф?")
    assert res.status == "limited" and res.stop_reason in ("repeated_tool_calls", "llm_call_limit", "tool_call_limit")
    assert (await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"] == []  # no fake "completed" turn


async def test_vector_store_down(stack):
    c = stack.client("alice")
    res = await c.send(await c.new_dialog(), "Сколько дней хранится корзина на Team?", faults="vector_store_down")
    assert res.status == "completed"
    audit = await _audit(c, res.request_id)
    assert audit["retrievals"][0]["degraded"].startswith("vector_store_unavailable")
    async with AsyncExitStack() as ctx:
        s = await start_stack(ctx, cfg=make_config("candidate"))
        hc = s.client("alice")
        res = await hc.send(await hc.new_dialog(), "корзина Team дней", faults="vector_store_down")
        audit = await _audit(hc, res.request_id)
        assert audit["retrievals"][0]["hits"], "hybrid falls back to lexical search"


async def test_same_dialog_conflict_other_dialogs_parallel(slow_stack):
    c = slow_stack.client("alice")
    d1, d2 = await c.new_dialog(), await c.new_dialog()
    a, b, other = await asyncio.gather(c.send(d1, "Сколько дней хранится корзина на Team?"),
                                       c.send(d1, "А на Business?"), c.send(d2, "А версии файла?"))
    statuses = sorted([a.http_status, b.http_status])
    assert statuses == [200, 409] and other.status == "completed"
    busy = a if a.http_status == 409 else b
    assert busy.error["detail"]["error"] == "dialog_busy"


async def test_chat_idempotency_key(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    r1 = await c.send(d, "Сколько дней хранится корзина на Team?", idempotency_key="m1")
    r2 = await c.send(d, "Сколько дней хранится корзина на Team?", idempotency_key="m1")
    assert r2.text == r1.text and r2.events[0][1].get("replayed")
    r3 = await c.send(d, "Другой текст", idempotency_key="m1")
    assert r3.http_status == 409
    assert len((await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"]) == 2


async def test_cancel_marks_request_and_keeps_history_clean(slow_stack):
    c = slow_stack.client("alice")
    d = await c.new_dialog()
    slow_stack.plan.errors = ["slow:3"]

    async def cancel_soon():
        for _ in range(50):
            await asyncio.sleep(0.05)
            tasks = slow_stack.app.state.tasks
            if tasks:
                rid = next(iter(tasks))
                return (await c.post(f"/v1/requests/{rid}/cancel")).json(), rid
        return None, None

    res, (cancel, rid) = await asyncio.gather(c.send(d, "Корзина на Team?"), cancel_soon())
    assert cancel == {"cancelled": True}
    assert res.status == "cancelled"
    req = (await c.get(f"/v1/requests/{rid}")).json()["request"]
    assert req["status"] == "cancelled"
    assert (await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"] == []


async def test_health_reports_llm_separately(stack):
    r = await stack.client("alice").get("/health/deps")
    body = r.json()
    assert body["postgres"]["status"] == "ok" and body["qdrant"]["status"] == "ok"
    assert body["llm"]["provider"] == "fake"


async def test_several_tool_calls_in_one_step(stack):
    stack.plan.parallel_tools = True
    c = stack.client("alice")
    res = await c.send(await c.new_dialog(), "Тариф и правила корзины?")
    assert res.status == "completed", res.error
    audit = await _audit(c, res.request_id)
    assert [t["name"] for t in audit["tool_calls"]] == ["get_account", "search_knowledge"]
    assert [r["origin"] for r in audit["retrievals"]] == ["auto", "tool"]


@release
async def test_one_ticket_per_proposal_across_keys_and_concurrency(stack):
    c = stack.client("alice")
    d = await c.new_dialog()
    p = await _propose(c, d)
    url = f"/v1/proposals/{p['proposal_id']}/confirm"
    r1, r2 = await asyncio.gather(c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "ka"}),
                                  c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "kb"}))
    ids = {r.json().get("ticket_id") for r in (r1, r2)} - {None}
    assert len(ids) == 1
    assert len([t for t in await stack.tickets() if t["origin"] == "api"]) == 1


@release
async def test_unknown_outcome_then_other_key_creates_no_duplicate():
    async with AsyncExitStack() as ctx:
        s = await start_stack(ctx, cfg=make_config(domain_api__max_retries=0))
        c = s.client("alice")
        d = await c.new_dialog()
        p = await _propose(c, d)
        await s.domain("POST", "/_faults", json={"kind": "lost_write_response_once"})
        url = f"/v1/proposals/{p['proposal_id']}/confirm"
        r1 = await c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "k1"})
        assert r1.status_code == 502 and r1.json()["error"] == "ticket_outcome_unknown_retry_with_same_key"
        r2 = await c.post(url, {"content_hash": p["content_hash"], "idempotency_key": "k2"})
        assert r2.status_code == 200
        assert len([t for t in await s.tickets() if t["origin"] == "api"]) == 1


async def test_domain_5xx_retried_and_unavailable_is_controlled(stack):
    c = stack.client("alice")
    d = await c.new_dialog()  # identity resolved and cached before faults are armed
    await stack.domain("POST", "/_faults", json={"kind": "error_5xx", "count": 1})
    res = await c.send(d, "Какой у моей организации сейчас тариф?")
    assert res.status == "completed" and "Team" in res.text and res.server_metrics["retries"] == 1
    await stack.domain("POST", "/_faults", json={"kind": "unavailable", "count": 10})
    res = await c.send(await c.new_dialog(), "Какой у моей организации сейчас тариф?")
    audit = await _audit(c, res.request_id)
    assert res.status == "completed" and audit["tool_calls"][0]["error"] == "upstream_error"


async def test_overload_returns_503_with_retry_after():
    async with AsyncExitStack() as ctx:
        s = await start_stack(ctx, cfg=make_config(budget__max_concurrent_requests=1, budget__queue_timeout_s=0.2),
                              chunk_delay_s=0.1)
        c = s.client("alice")
        d1, d2 = await c.new_dialog(), await c.new_dialog()
        a, b = await asyncio.gather(c.send(d1, "Сколько дней хранится корзина на Team?"),
                                    c.send(d2, "Сколько версий файла на Team?"))
        assert sorted([a.http_status, b.http_status]) == [200, 503]
