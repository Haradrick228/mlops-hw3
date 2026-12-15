"""Ticket proposals and their explicit confirmation.

* The model can only PROPOSE (tool create_ticket). A proposal has an id and a content hash.
* A new proposal in the same dialog supersedes the previous pending one (edit => new confirmation).
* Confirmation is a separate API call bound to (user, proposal_id, content_hash, idempotency_key).
* Idempotency scope: (namespace, user_id, idempotency_key). Same key + same proposal/hash => the
  same result (replay, no new ticket); same key + other proposal/hash => 409 conflict.
* The domain call uses a key derived from the proposal only, so a retry after a lost response
  (with the same or another client key) and concurrent confirmations return the same ticket.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any

from nimbus.agent.domain_client import DomainClient, DomainError
from nimbus.agent.rag import Identity
from nimbus.agent.store import AppStore, j

IDEM_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


class ConfirmError(Exception):
    def __init__(self, status: int, code: str, extra: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.status, self.code, self.extra = status, code, extra or {}


def content_hash(content: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


class ProposalService:
    def __init__(self, store: AppStore, domain: DomainClient) -> None:
        self.store, self.domain = store, domain

    async def propose(self, ident: Identity, dialog_id: str, request_id: str, content: dict[str, Any]) -> dict:
        pid = str(uuid.uuid4())
        h = content_hash(content)
        async with self.store.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "update proposals set status='superseded', superseded_by=%s where dialog_id=%s and user_id=%s "
                "and namespace=%s and status='pending'", (pid, dialog_id, ident.user_id, ident.namespace))
            await conn.execute(
                "insert into proposals(id,namespace,dialog_id,user_id,tenant_id,content,content_hash,status,request_id) "
                "values (%s,%s,%s,%s,%s,%s,%s,'pending',%s)",
                (pid, ident.namespace, dialog_id, ident.user_id, ident.tenant_id, j(content), h, request_id))
        return {"id": pid, "content": content, "content_hash": h, "status": "pending"}

    async def list_for_dialog(self, ident: Identity, dialog_id: str) -> list[dict[str, Any]]:
        return await self.store.all(
            "select id::text, content, content_hash, status, ticket_id, superseded_by::text, created_at::text "
            "from proposals where dialog_id=%s and user_id=%s and namespace=%s order by created_at",
            (dialog_id, ident.user_id, ident.namespace))

    async def confirm(self, ident: Identity, token: str, proposal_id: str, given_hash: str,
                      idem_key: str) -> dict[str, Any]:
        if not IDEM_RE.match(idem_key):
            raise ConfirmError(400, "bad_idempotency_key")
        try:
            uuid.UUID(proposal_id)
        except ValueError:
            raise ConfirmError(404, "proposal_not_found") from None
        prev = await self.store.one(
            "select proposal_id::text, content_hash, status, ticket_id from confirmations where namespace=%s and "
            "user_id=%s and idempotency_key=%s", (ident.namespace, ident.user_id, idem_key))
        if prev and (prev["proposal_id"] != proposal_id or prev["content_hash"] != given_hash):
            raise ConfirmError(409, "idempotency_key_reused_with_different_proposal")
        if prev and prev["status"] == "created":
            return {"ticket_id": prev["ticket_id"], "proposal_id": proposal_id, "replayed": True}
        prop = await self.store.one(
            "select id::text, user_id, content, content_hash, status, ticket_id from proposals where id=%s and "
            "namespace=%s", (proposal_id, ident.namespace))
        if prop is None or prop["user_id"] != ident.user_id:
            raise ConfirmError(404, "proposal_not_found")  # foreign proposals are indistinguishable from missing
        if prop["content_hash"] != given_hash:
            raise ConfirmError(409, "proposal_content_changed")
        if prop["status"] == "superseded":
            raise ConfirmError(409, "proposal_superseded")
        if prop["status"] == "confirmed" and not prev:
            raise ConfirmError(409, "proposal_already_confirmed", {"ticket_id": prop["ticket_id"]})
        if not prev:
            await self.store.exec(
                "insert into confirmations(namespace,user_id,idempotency_key,proposal_id,content_hash,status) "
                "values (%s,%s,%s,%s,%s,'pending') on conflict do nothing",
                (ident.namespace, ident.user_id, idem_key, proposal_id, given_hash))
        # one domain key per PROPOSAL: whatever client keys are used (retries after an unknown outcome,
        # concurrent confirmations), the domain service creates at most one ticket for a proposal
        domain_key = f"proposal-{proposal_id}"
        try:
            body, retries = await self.domain.create_ticket(token, ident.namespace, prop["content"], domain_key)
        except DomainError as e:
            await self.store.exec(
                "update confirmations set error=%s, updated_at=now() where namespace=%s and user_id=%s and "
                "idempotency_key=%s", (str(e), ident.namespace, ident.user_id, idem_key))
            status = 502 if e.retryable else 422
            raise ConfirmError(status, "ticket_outcome_unknown_retry_with_same_key" if e.retryable
                               else f"ticket_rejected:{e.code}") from e
        tid = body["ticket"]["ticket_id"]
        async with self.store.pool.connection() as conn, conn.transaction():
            await conn.execute(
                "update confirmations set status='created', ticket_id=%s, error=null, updated_at=now() where "
                "namespace=%s and user_id=%s and idempotency_key=%s", (tid, ident.namespace, ident.user_id, idem_key))
            await conn.execute("update proposals set status='confirmed', ticket_id=%s where id=%s", (tid, proposal_id))
        return {"ticket_id": tid, "proposal_id": proposal_id, "replayed": bool(body.get("replayed")),
                "transport_retries": retries}
