"""Minimal client for the agent API (used by the CLI chat, eval runner and load generator).

Client-side timing: `first_text_ms` is measured at the first non-empty `delta` event, never at
service events (meta/status)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class StreamResult:
    http_status: int
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    text: str = ""
    request_id: str | None = None
    status: str | None = None
    stop_reason: str | None = None
    client_first_text_ms: float | None = None
    client_total_ms: float = 0.0
    server_metrics: dict[str, Any] = field(default_factory=dict)
    proposals: list[dict[str, Any]] = field(default_factory=list)
    sources: dict[str, Any] = field(default_factory=dict)
    error: Any = None


class AgentClient:
    def __init__(self, base_url: str, token: str, namespace: str = "default", timeout: float = 180,
                 transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport,
                                      headers={"Authorization": f"Bearer {token}", "X-Namespace": namespace})

    async def aclose(self) -> None:
        await self.http.aclose()

    async def new_dialog(self) -> str:
        r = await self.http.post("/v1/dialogs")
        r.raise_for_status()
        return r.json()["dialog_id"]  # type: ignore[no-any-return]

    async def send(self, dialog_id: str, text: str, idempotency_key: str | None = None,
                   faults: str | None = None, cancel_after_first_text: bool = False) -> StreamResult:
        headers = {}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if faults:
            headers["X-Fault"] = faults
        t0 = time.perf_counter()
        res = StreamResult(http_status=0)
        async with self.http.stream("POST", f"/v1/dialogs/{dialog_id}/messages", json={"text": text},
                                    headers=headers) as r:
            res.http_status = r.status_code
            if r.status_code != 200:
                res.error = json.loads((await r.aread()) or b"{}")
                res.client_total_ms = (time.perf_counter() - t0) * 1000
                return res
            name = None
            async for line in r.aiter_lines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:") and name:
                    data = json.loads(line[5:].strip())
                    res.events.append((name, data))
                    if name == "meta":
                        res.request_id = data.get("request_id")
                    elif name == "delta":
                        if data["text"].strip() and res.client_first_text_ms is None:
                            res.client_first_text_ms = (time.perf_counter() - t0) * 1000
                        res.text += data["text"]
                        if cancel_after_first_text:
                            break
                    elif name == "reset":
                        res.text = res.text[: len(res.text) - int(data.get("discard_chars", 0))]
                    elif name == "proposal":
                        res.proposals.append(data)
                    elif name == "sources":
                        res.sources = data
                    elif name == "error":
                        res.error = data
                    elif name == "done":
                        res.status, res.stop_reason = data.get("status"), data.get("stop_reason")
                        res.server_metrics = data
                    name = None
        res.client_total_ms = (time.perf_counter() - t0) * 1000
        return res

    async def get(self, path: str) -> httpx.Response:
        return await self.http.get(path)

    async def post(self, path: str, body: Any = None, headers: dict[str, str] | None = None) -> httpx.Response:
        return await self.http.post(path, json=body, headers=headers)

    async def put(self, path: str, body: Any) -> httpx.Response:
        return await self.http.put(path, json=body)

    async def delete(self, path: str, headers: dict[str, str] | None = None) -> httpx.Response:
        return await self.http.delete(path, headers=headers)
