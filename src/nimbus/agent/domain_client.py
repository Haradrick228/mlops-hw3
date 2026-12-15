"""HTTP client to the domain service. Only fixed endpoints are reachable (no model-supplied URLs).

Reads retry on 5xx/timeouts. Ticket creation always carries an Idempotency-Key, so a retry after a
lost response returns the ticket that was already created instead of a second one.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx

from nimbus.common.config import DomainApiCfg


class DomainError(Exception):
    def __init__(self, status: int, code: str, retryable: bool = False) -> None:
        super().__init__(f"{status} {code}")
        self.status, self.code, self.retryable = status, code, retryable


class DomainClient:
    def __init__(self, base_url: str, cfg: DomainApiCfg, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.cfg = cfg
        self.http = httpx.AsyncClient(base_url=base_url, timeout=cfg.timeout_s, transport=transport)
        self.retries_total = 0

    async def aclose(self) -> None:
        await self.http.aclose()

    async def _call(self, method: str, path: str, token: str, namespace: str, *, json: Any = None,
                    headers: dict[str, str] | None = None, retry_writes: bool = False,
                    deadline: float | None = None) -> tuple[dict[str, Any], int]:
        h = {"Authorization": f"Bearer {token}", "X-Namespace": namespace, **(headers or {})}
        attempts = self.cfg.max_retries + 1
        last: DomainError | None = None
        for attempt in range(attempts):
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise DomainError(504, "request_deadline_exceeded")
            try:
                r = await self.http.request(method, path, json=json, headers=h)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = DomainError(503, f"transport:{type(e).__name__}", retryable=True)
            else:
                if r.status_code < 400:
                    return r.json(), attempt
                code = _code(r)
                if r.status_code >= 500:
                    last = DomainError(r.status_code, code, retryable=True)
                else:
                    raise DomainError(r.status_code, code)
            if method != "GET" and not retry_writes:
                break
            if attempt + 1 < attempts:
                self.retries_total += 1
                await asyncio.sleep(self.cfg.backoff_base_s * (2 ** attempt))
        assert last is not None
        raise last

    async def me(self, token: str, ns: str) -> dict[str, Any]:
        return (await self._call("GET", "/v1/me", token, ns))[0]

    async def account(self, token: str, ns: str, deadline: float | None = None) -> tuple[dict[str, Any], int]:
        return await self._call("GET", "/v1/account", token, ns, deadline=deadline)

    async def service_status(self, token: str, ns: str, service_id: str, region: str,
                             deadline: float | None = None) -> tuple[dict[str, Any], int]:
        return await self._call("GET", f"/v1/services/{quote(service_id, safe='')}/status?region={quote(region)}",
                                token, ns, deadline=deadline)

    async def ticket(self, token: str, ns: str, ticket_id: str,
                     deadline: float | None = None) -> tuple[dict[str, Any], int]:
        return await self._call("GET", f"/v1/tickets/{quote(ticket_id, safe='')}", token, ns, deadline=deadline)

    async def create_ticket(self, token: str, ns: str, payload: dict[str, Any], idempotency_key: str,
                            ) -> tuple[dict[str, Any], int]:
        # writes are retried ONLY because the idempotency key makes the retry safe
        return await self._call("POST", "/v1/tickets", token, ns, json=payload,
                                headers={"Idempotency-Key": idempotency_key}, retry_writes=True)


def _code(r: httpx.Response) -> str:
    try:
        d = r.json().get("detail", r.json())
        return str(d.get("error", d)) if isinstance(d, dict) else str(d)
    except Exception:
        return r.text[:100]
