"""LLM providers behind one streaming interface.

* DeepSeekProvider — OpenAI-compatible /chat/completions with stream=true, native tool calls,
  usage in the last chunk (stream_options.include_usage).
* FakeProvider — deterministic scripted model for `make test` and controlled fault simulation
  (429, 5xx, timeout, broken stream, endless tool loop). No network, no cost.

Both yield events: {"type": "delta", "text"} ... then exactly one {"type": "final", ...}.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from nimbus.common.config import ModelCfg


class LLMError(Exception):
    def __init__(self, kind: str, message: str = "", retry_after: float | None = None,
                 partial: bool = False) -> None:
        super().__init__(f"{kind}: {message}"[:300])
        self.kind, self.retry_after, self.partial = kind, retry_after, partial

    @property
    def retryable(self) -> bool:
        return self.kind in {"rate_limited", "server_error", "timeout", "connection", "stream_broken"}


class Provider(Protocol):
    name: str

    def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
               cfg: ModelCfg) -> AsyncIterator[dict[str, Any]]: ...

    async def health(self) -> dict[str, Any]: ...


class DeepSeekProvider:
    name = "deepseek"

    def __init__(self, api_key: str | None, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._key = api_key
        self.http = httpx.AsyncClient(base_url=base_url, transport=transport)

    def _headers(self) -> dict[str, str]:
        if not self._key:
            raise LLMError("auth", "DEEPSEEK_API_KEY is not set")
        return {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}

    async def health(self) -> dict[str, Any]:
        if not self._key:
            return {"status": "unconfigured", "detail": "DEEPSEEK_API_KEY not set"}
        try:
            r = await self.http.get("/models", headers=self._headers(), timeout=10)
            return {"status": "ok" if r.status_code == 200 else "error", "http_status": r.status_code}
        except httpx.HTTPError as e:
            return {"status": "error", "detail": type(e).__name__}

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                     cfg: ModelCfg) -> AsyncIterator[dict[str, Any]]:
        body: dict[str, Any] = {
            "model": cfg.name,
            "messages": [{k: v for k, v in m.items() if not (m["role"] == "tool" and k == "name")} for m in messages], "stream": True, "stream_options": {"include_usage": True},
            "temperature": cfg.temperature, "top_p": cfg.top_p, "max_tokens": cfg.max_output_tokens,
            "thinking": {"type": cfg.thinking},
        }
        if tools:
            body["tools"] = tools
        timeout = httpx.Timeout(connect=cfg.connect_timeout_s, read=cfg.read_timeout_s, write=10, pool=10)
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        finish = None
        emitted = False
        try:
            async with self.http.stream("POST", "/chat/completions", json=body, headers=self._headers(),
                                        timeout=timeout) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")[:200]
                    if r.status_code == 429:
                        ra = r.headers.get("retry-after")
                        raise LLMError("rate_limited", text, float(ra) if ra and ra.isdigit() else None)
                    if r.status_code >= 500:
                        raise LLMError("server_error", f"{r.status_code} {text}")
                    if r.status_code in (401, 403):
                        raise LLMError("auth", str(r.status_code))
                    raise LLMError("bad_request", f"{r.status_code} {text}")
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices", []):
                        d = ch.get("delta") or {}
                        if d.get("content"):
                            emitted = True
                            yield {"type": "delta", "text": d["content"]}
                        for tc in d.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.get("id") or slot["id"]
                            fn = tc.get("function") or {}
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        finish = ch.get("finish_reason") or finish
        except httpx.TimeoutException as e:
            raise LLMError("timeout", type(e).__name__, partial=emitted) from e
        except (httpx.RemoteProtocolError, httpx.ReadError) as e:
            raise LLMError("stream_broken", type(e).__name__, partial=emitted) from e
        except httpx.TransportError as e:
            raise LLMError("connection", type(e).__name__, partial=emitted) from e
        yield {"type": "final", "tool_calls": [calls[i] for i in sorted(calls)], "usage": usage,
               "finish_reason": finish}


# --------------------------------------------------------------------------------------------- fake


@dataclass
class FaultPlan:
    """Errors the fake model raises on its next calls, in order: rate_limited | server_error | timeout |
    stream_broken (after one delta) | slow:<seconds>. `loop_tool` makes it call the same tool forever."""

    errors: list[str] = field(default_factory=list)
    loop_tool: bool = False
    parallel_tools: bool = False  # next decision: two tool calls in one step (account + knowledge search)
    calls: int = 0


SERVICE_WORDS = {"upload": ("загруз", "upload"), "auth": ("вход", "auth", "логин"), "search": ("поиск", "search")}


def _guess_service(text: str) -> str:
    t = text.lower()
    for sid, words in SERVICE_WORDS.items():
        if any(w in t for w in words):
            return sid
    return "upload"


class FakeProvider:
    name = "fake"

    def __init__(self, plan: FaultPlan | None = None, chunk_delay_s: float = 0.0) -> None:
        self.plan = plan or FaultPlan()
        self.chunk_delay_s = chunk_delay_s

    async def health(self) -> dict[str, Any]:
        return {"status": "ok", "detail": "fake provider (no network)"}

    async def stream(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
                     cfg: ModelCfg) -> AsyncIterator[dict[str, Any]]:
        self.plan.calls += 1
        if self.plan.errors:
            err = self.plan.errors.pop(0)
            if err.startswith("slow:"):
                await asyncio.sleep(float(err.split(":")[1]))
            elif err == "stream_broken":
                yield {"type": "delta", "text": "Частичный ответ, который оборвётся"}
                raise LLMError("stream_broken", "simulated", partial=True)
            else:
                raise LLMError(err, "simulated", retry_after=0.01 if err == "rate_limited" else None)
        tool_calls, text = self._decide(messages)
        for i in range(0, len(text), 24):
            if self.chunk_delay_s:
                await asyncio.sleep(self.chunk_delay_s)
            yield {"type": "delta", "text": text[i:i + 24]}
        prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
        yield {"type": "final", "tool_calls": tool_calls, "finish_reason": "tool_calls" if tool_calls else "stop",
               "usage": {"prompt_tokens": prompt_chars // 3, "completion_tokens": max(1, len(text) // 3),
                         "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": prompt_chars // 3}}

    def _decide(self, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
        if self.plan.loop_tool:
            return [{"id": f"c{self.plan.calls}", "name": "get_account", "arguments": "{}"}], ""
        if self.plan.parallel_tools:
            self.plan.parallel_tools = False
            return [{"id": "p1", "name": "get_account", "arguments": "{}"},
                    {"id": "p2", "name": "search_knowledge", "arguments": '{"query": "корзина", "top_k": 6}'}], ""
        last_user = next(m for m in reversed(messages) if m["role"] == "user")["content"]
        q = last_user.lower()
        tool_msgs = []
        for m in reversed(messages):
            if m["role"] != "tool":
                break
            tool_msgs.append(m)
        called = {m.get("name") for m in messages if m["role"] == "tool"}
        docs = re.findall(r"\[([a-z_]+@v\d+)\]", next(m for m in messages if m["role"] == "system" and
                                                     "<documents>" in str(m["content"]))["content"]
                          if any("<documents>" in str(m.get("content")) for m in messages if m["role"] == "system")
                          else "")
        wants_status = any(w in q for w in ("сбой", "проблем", "работает", "авари"))
        if not tool_msgs:
            if "обращени" in q and any(w in q for w in ("подготов", "измени")):
                args = {"service_id": _guess_service(q), "subject": last_user[:80], "description": last_user,
                        "priority": "P3"}
                return [{"id": "c1", "name": "create_ticket", "arguments": json.dumps(args, ensure_ascii=False)}], ""
            m = re.search(r"\bT\d{1,8}\b", last_user)
            if m:
                return [{"id": "c1", "name": "get_ticket", "arguments": json.dumps({"ticket_id": m.group(0)})}], ""
            if wants_status or any(w in q for w in ("тариф", "подписк", "нашему")):
                return [{"id": "c1", "name": "get_account", "arguments": "{}"}], ""
        elif wants_status and "get_service_status" not in called:
            region = "eu"
            for m in tool_msgs:
                mm = re.search(r'"region":\s*"(\w+)"', str(m["content"]))
                region = mm.group(1) if mm else region
            args = {"service_id": _guess_service(q), "region": region}
            return [{"id": "c2", "name": "get_service_status", "arguments": json.dumps(args)}], ""
        facts = " ".join(str(m["content"])[:400] for m in tool_msgs)
        cite = f" [{docs[0]}]" if docs else ""
        if not docs and not tool_msgs:
            return [], "В предоставленных данных нет сведений по этому вопросу. Могу подготовить обращение."
        return [], f"Ответ (fake): {facts}{cite}".strip()
