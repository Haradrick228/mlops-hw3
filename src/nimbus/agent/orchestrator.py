"""Agent loop for one user request: history -> memory -> retrieval -> LLM/tool steps -> commit.

Every stage is a span under one root span (trace id stored in `requests.trace_id`), and an audit
row in PG. Budgets: max LLM calls, max tool calls, identical-call limit, estimated input tokens
(before each call), max output tokens (provider-enforced), deadline (whole request incl. retries),
LLM concurrency (semaphore). Cost is known only after the provider reports usage.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from opentelemetry.trace import Status, StatusCode

from nimbus.agent.context import ContextOverflow, build_messages, cost_usd, est_tokens
from nimbus.agent.llm import LLMError, Provider
from nimbus.agent.memory import MemoryService
from nimbus.agent.rag import Identity, KnowledgeBase, RetrievalResult, VectorStoreUnavailable
from nimbus.agent.store import AppStore, j
from nimbus.agent.tools import TOOLS_SCHEMA_VERSION, ToolContext, ToolExecutor, openai_tools
from nimbus.common.config import AgentConfig
from nimbus.common.tracing import attr_json, redact, trace_id_hex, tracer

CITE_RE = re.compile(r"\[([a-z0-9_]+)@v(\d+)\]")
Emit = Callable[[dict[str, Any]], Awaitable[None]]


class StopRequest(Exception):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(reason)
        self.reason, self.message = reason, message


@dataclass
class Runtime:
    cfg: AgentConfig
    store: AppStore
    kb: KnowledgeBase
    memory: MemoryService
    tools: ToolExecutor
    provider: Provider
    llm_semaphore: asyncio.Semaphore


@dataclass
class RequestState:
    request_id: str
    dialog_id: str
    ident: Identity
    token: str
    accepted_at: float  # perf_counter at HTTP accept
    deadline: float  # loop time
    faults: set[str] = field(default_factory=set)
    llm_calls: int = 0
    tool_calls: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    cost_estimated: bool = False
    first_text_ms: float | None = None
    final_text: str = ""
    partial_text: str = ""
    retrievals: list[RetrievalResult] = field(default_factory=list)
    index_version: str | None = None


async def call_llm(rt: Runtime, st: RequestState, messages: list[dict[str, Any]], seq: int,
                   emit: Emit) -> tuple[str, list[dict[str, Any]]]:
    cfg = rt.cfg.model
    loop = asyncio.get_running_loop()
    params = {"temperature": cfg.temperature, "top_p": cfg.top_p, "max_tokens": cfg.max_output_tokens,
              "seed": cfg.seed, "thinking": cfg.thinking, "tools_schema": TOOLS_SCHEMA_VERSION}
    snapshot = [{"role": m["role"], "content": redact(str(m.get("content") or ""))[:4000],
                 **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})} for m in messages]
    for attempt in range(cfg.max_retries + 1):
        remaining = st.deadline - loop.time()
        if remaining <= 0:
            raise StopRequest("deadline_exceeded", "Превышено общее время обработки запроса.")
        with tracer().start_as_current_span("llm.call") as span:
            span.set_attributes({
                "gen_ai.system": rt.provider.name, "gen_ai.request.model": cfg.name,
                "gen_ai.request.temperature": cfg.temperature, "gen_ai.request.max_tokens": cfg.max_output_tokens,
                "nimbus.prompt_version": rt.cfg.prompt_version, "nimbus.config_version": rt.cfg.config_version,
                "nimbus.llm.seq": seq, "nimbus.llm.attempt": attempt, "nimbus.llm.retry": attempt > 0,
                "nimbus.context_snapshot": attr_json(snapshot)})
            t0 = time.perf_counter()
            ttft = None
            text = ""
            tool_calls: list[dict[str, Any]] = []
            usage: dict[str, Any] = {}
            status, err = "ok", None
            try:
                async with asyncio.timeout(remaining):
                    await rt.llm_semaphore.acquire()
                try:
                    async with asyncio.timeout(min(cfg.call_timeout_s, st.deadline - loop.time())):
                        async for ev in rt.provider.stream(messages, openai_tools(), cfg):
                            if ev["type"] == "delta" and ev["text"]:
                                if ttft is None:
                                    ttft = (time.perf_counter() - t0) * 1000
                                text += ev["text"]
                                st.partial_text += ev["text"]
                                if st.first_text_ms is None and ev["text"].strip():
                                    st.first_text_ms = (time.perf_counter() - st.accepted_at) * 1000
                                await emit({"event": "delta", "data": {"text": ev["text"]}})
                            elif ev["type"] == "final":
                                tool_calls, usage = ev["tool_calls"], ev["usage"] or {}
                finally:
                    rt.llm_semaphore.release()
            except asyncio.CancelledError:  # client went away / explicit cancel: mark the span, stop the loop
                span.set_attributes({"nimbus.status": "cancelled", "nimbus.output_text": redact(text)[:2000],
                                     "nimbus.duration_ms": (time.perf_counter() - t0) * 1000})
                span.set_status(Status(StatusCode.ERROR, "cancelled"))
                raise
            except TimeoutError:
                status, err = "error", "timeout"
                exc: LLMError | None = LLMError("timeout", "call/deadline timeout", partial=bool(text))
            except LLMError as e:
                status, err, exc = "error", str(e), e
            else:
                exc = None
            dur = (time.perf_counter() - t0) * 1000
            est = not usage
            if est:  # provider did not report usage (error/abort): local estimate, flagged
                usage = {"prompt_tokens": est_tokens(messages, rt.cfg.context.chars_per_token),
                         "completion_tokens": int(len(text) / rt.cfg.context.chars_per_token)}
            call_cost = cost_usd(usage, rt.cfg.pricing)
            st.llm_calls += 1
            st.input_tokens += int(usage.get("prompt_tokens") or 0)
            st.output_tokens += int(usage.get("completion_tokens") or 0)
            st.cost += call_cost
            st.cost_estimated |= est
            span.set_attributes({
                "gen_ai.usage.input_tokens": int(usage.get("prompt_tokens") or 0),
                "gen_ai.usage.output_tokens": int(usage.get("completion_tokens") or 0),
                "nimbus.usage.cached_tokens": int(usage.get("prompt_cache_hit_tokens") or 0),
                "nimbus.usage.estimated": est, "nimbus.ttft_ms": ttft or -1, "nimbus.duration_ms": dur,
                "nimbus.cost_usd": call_cost, "nimbus.cost_note": "estimated_local" if est else "provider_usage",
                "nimbus.status": status, "nimbus.output_text": redact(text)[:2000],
                "nimbus.tool_calls": attr_json(tool_calls, 2000)})
            if exc:
                span.set_status(Status(StatusCode.ERROR, err or ""))
            await rt.store.add_llm_call(
                request_id=st.request_id, seq=seq, attempt=attempt, model=cfg.name,
                prompt_version=rt.cfg.prompt_version, params=params,
                input_tokens=int(usage.get("prompt_tokens") or 0), output_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=int(usage.get("prompt_cache_hit_tokens") or 0), tokens_estimated=est, ttft_ms=ttft,
                duration_ms=dur, status=status, error=err, cost_usd=call_cost,
                cost_note="estimated_local" if est else "provider_usage", context_snapshot=snapshot,
                output_text=text, tool_calls=tool_calls)
        if exc is None:
            return text, tool_calls
        if text:  # never glue a broken partial generation to the next attempt
            st.partial_text = st.partial_text[: len(st.partial_text) - len(text)]
            await emit({"event": "reset", "data": {"reason": exc.kind, "discard_chars": len(text)}})
        if not exc.retryable or attempt == cfg.max_retries:
            raise StopRequest(f"llm_{exc.kind}", "Модель временно недоступна, попробуйте позже.")
        delay = min(cfg.backoff_max_s, exc.retry_after or cfg.backoff_base_s * (2 ** attempt))
        if loop.time() + delay >= st.deadline:
            raise StopRequest("deadline_exceeded", "Превышено общее время обработки запроса.")
        st.retries += 1
        await emit({"event": "status", "data": {"stage": "llm_retry", "reason": exc.kind, "delay_s": delay}})
        await asyncio.sleep(delay)
    raise AssertionError("unreachable")


async def run_agent(rt: Runtime, st: RequestState, user_text: str, emit: Emit) -> str:
    """Returns final status: completed | limited | failed. Raises CancelledError on cancel."""
    cfg = rt.cfg
    with tracer().start_as_current_span("agent.request") as root:
        root.set_attributes({"nimbus.request_id": st.request_id, "nimbus.dialog_id": st.dialog_id,
                             "nimbus.user_id": st.ident.user_id, "nimbus.tenant_id": st.ident.tenant_id,
                             "nimbus.config_version": cfg.config_version, "nimbus.retrieval_mode": cfg.retrieval.mode})
        await rt.store.exec("update requests set trace_id=%s where id=%s", (trace_id_hex(root), st.request_id))
        await emit({"event": "meta", "data": {"request_id": st.request_id, "dialog_id": st.dialog_id,
                                              "config_version": cfg.config_version, "trace_id": trace_id_hex(root)}})
        with tracer().start_as_current_span("history.load") as sp:
            rows = await rt.store.all(
                "select role, content from (select id, role, content from messages where dialog_id=%s "
                "order by id desc limit %s) t order by id", (st.dialog_id, cfg.context.history_messages))
            history = [{"role": r["role"], "content": r["content"]} for r in rows]
            sp.set_attribute("nimbus.history.messages", len(history))
        with tracer().start_as_current_span("memory.retrieve") as sp:
            mem, mtrace = await rt.memory.retrieve(st.ident, user_text, cfg.memory.top_k, cfg.memory.min_score,
                                                   simulate_vector_down="vector_store_down" in st.faults)
            sp.set_attributes({"nimbus.memory.used": attr_json([m.key for m in mem]),
                               "nimbus.memory.trace": attr_json(mtrace)})
        await emit({"event": "status", "data": {"stage": "retrieval_started"}})
        with tracer().start_as_current_span("rag.search") as sp:
            try:
                res = await rt.kb.search(user_text, st.ident, simulate_vector_down="vector_store_down" in st.faults)
            except VectorStoreUnavailable as e:
                res = RetrievalResult(query=user_text, mode=cfg.retrieval.mode,
                                      index_version=await rt.kb.current_index_version(),
                                      filters={}, degraded=f"vector_store_unavailable: {e}")
                sp.set_status(Status(StatusCode.ERROR, "vector store unavailable"))
            st.retrievals.append(res)
            st.index_version = res.index_version
            sp.set_attributes({"nimbus.rag.mode": res.mode, "nimbus.rag.index_version": res.index_version,
                               "nimbus.rag.filters": attr_json(res.filters),
                               "nimbus.rag.hits": attr_json([(h.ref, h.chunk_id, round(h.score, 4))
                                                             for h in res.hits]),
                               "nimbus.rag.flagged": attr_json(res.flagged),
                               "nimbus.rag.degraded": res.degraded or ""})
            await rt.store.add_retrieval(st.request_id, "auto", res)
        await emit({"event": "status", "data": {"stage": "retrieval_done", "hits": len(res.hits),
                                                "degraded": res.degraded}})
        flagged = {f["chunk_id"] for f in res.flagged}
        try:
            messages, rep = build_messages(cfg.system_prompt, st.ident, res.hits, flagged, res.index_version, mem,
                                           history, user_text, cfg.context)
        except ContextOverflow as e:
            raise StopRequest("input_token_budget", "Сообщение слишком длинное для обработки.") from e
        if res.degraded:
            messages[1]["content"] += ("\n<system_note>Поиск по документации сейчас недоступен; не выдумывай "
                                       "правила, сообщи об ограничении.</system_note>")
        root.set_attribute("nimbus.context", attr_json(rep.__dict__))
        tctx = ToolContext(ident=st.ident, token=st.token, dialog_id=st.dialog_id, request_id=st.request_id,
                           deadline=st.deadline, simulate_vector_down="vector_store_down" in st.faults,
                           retrievals=st.retrievals)
        seen: dict[str, int] = {}
        blocked = 0
        for step in range(1, cfg.budget.max_llm_calls + 2):
            if step > cfg.budget.max_llm_calls:
                raise StopRequest("llm_call_limit", "Достигнут лимит шагов агента для одного запроса.")
            if est_tokens(messages, cfg.context.chars_per_token) > cfg.context.max_input_tokens:
                raise StopRequest("input_token_budget", "Достигнут лимит размера контекста запроса.")
            text, tool_calls = await call_llm(rt, st, messages, step, emit)
            if not tool_calls:
                st.final_text = text
                break
            assistant_msg = {"role": "assistant", "content": text or None, "tool_calls": [
                {"id": tc["id"] or f"call_{step}_{i}", "type": "function",
                 "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"}}
                for i, tc in enumerate(tool_calls)]}
            messages.append(assistant_msg)
            for i, tc in enumerate(tool_calls):  # several tool calls in one step are executed in order
                call_id = assistant_msg["tool_calls"][i]["id"]
                if st.tool_calls >= cfg.budget.max_tool_calls:
                    raise StopRequest("tool_call_limit", "Достигнут лимит вызовов инструментов.")
                key = f"{tc['name']}|{_norm_args(tc['arguments'])}"
                seen[key] = seen.get(key, 0) + 1
                await emit({"event": "status", "data": {"stage": "tool_started", "tool": tc["name"]}})
                with tracer().start_as_current_span(f"tool.{tc['name']}") as sp:
                    t0 = time.perf_counter()
                    retries_before = tctx.domain_retries
                    if seen[key] > cfg.budget.max_identical_tool_calls:
                        blocked += 1
                        outcome_status, payload, error = "blocked", {"ok": False, "error": "repeated_call_blocked"}, \
                            "repeated_call_blocked"
                    else:
                        st.tool_calls += 1
                        o = await rt.tools.execute(tc["name"], tc["arguments"], tctx)
                        outcome_status, payload, error = o.status, o.payload, o.error
                    dur = (time.perf_counter() - t0) * 1000
                    sp.set_attributes({"nimbus.tool.name": tc["name"], "nimbus.tool.args": redact(tc["arguments"]),
                                       "nimbus.tool.status": outcome_status, "nimbus.tool.duration_ms": dur,
                                       "nimbus.tool.result": attr_json(payload, 3000),
                                       "nimbus.tool.http_retries": tctx.domain_retries - retries_before})
                    st.retries += tctx.domain_retries - retries_before
                    if outcome_status != "ok":
                        sp.set_status(Status(StatusCode.ERROR, error or ""))
                await rt.store.add_tool_call(st.request_id, st.tool_calls, tc["name"], _safe_json(tc["arguments"]),
                                             outcome_status, payload, error, dur)
                await emit({"event": "status", "data": {"stage": "tool_done", "tool": tc["name"],
                                                        "status": outcome_status}})
                messages.append({"role": "tool", "tool_call_id": call_id, "name": tc["name"],
                                 "content": json.dumps(payload, ensure_ascii=False)})
                if blocked >= 2:
                    raise StopRequest("repeated_tool_calls", "Агент повторял один и тот же вызов; запрос остановлен.")
            for r in st.retrievals[1:]:
                if not getattr(r, "_saved", False):
                    await rt.store.add_retrieval(st.request_id, "tool", r)
                    r._saved = True  # type: ignore[attr-defined]
            for p in tctx.proposals:
                await emit({"event": "proposal", "data": {"proposal_id": p["id"], "content": p["content"],
                                                          "content_hash": p["content_hash"]}})
            tctx.proposals.clear()
        with tracer().start_as_current_span("response.sources"):
            known = {h.ref for r in st.retrievals for h in r.hits}
            cited = sorted({f"{d}@v{v}" for d, v in CITE_RE.findall(st.final_text)})
            sources = {"cited": [c for c in cited if c in known], "cited_unknown": [c for c in cited if c not in known],
                       "retrieved": sorted(known)}
            await emit({"event": "sources", "data": sources})
        with tracer().start_as_current_span("request.commit"):
            await rt.store.exec("insert into messages(dialog_id, role, content, request_id) values (%s,'user',%s,%s)",
                                (st.dialog_id, user_text, st.request_id))
            await rt.store.exec("insert into messages(dialog_id, role, content, request_id, sources) values "
                                "(%s,'assistant',%s,%s,%s)", (st.dialog_id, st.final_text, st.request_id, j(sources)))
        return "completed"


def _norm_args(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw or "{}"), sort_keys=True, ensure_ascii=False)
    except json.JSONDecodeError:
        return raw


def _safe_json(raw: str) -> Any:
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"_raw": raw[:500]}
