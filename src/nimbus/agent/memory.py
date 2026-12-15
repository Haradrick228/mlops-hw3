"""Long-term user memory.

Source of truth: PG `memory_facts` (owner, stable id, version, deleted flag). Qdrant collection
`<prefix>user_memory` is only a semantic index: every vector hit is re-checked against PG
(same fact id, same version, not deleted, same owner) before it may enter a model context, so a
lagging/stale vector index can never resurrect a deleted or replaced fact. `rebuild_index`
recreates the vectors from PG (deleted facts are skipped).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from nimbus.agent.embeddings import Embedder
from nimbus.agent.rag import NS_UUID, Identity
from nimbus.agent.store import AppStore


@dataclass
class MemoryHit:
    fact_id: str
    key: str
    value: str
    version: int
    score: float


class MemoryService:
    def __init__(self, store: AppStore, qdrant: AsyncQdrantClient, embedder: Embedder, prefix: str = "") -> None:
        self.store, self.qdrant, self.embedder = store, qdrant, embedder
        self.collection = f"{prefix}user_memory"

    async def ensure_collection(self) -> None:
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(
                self.collection, vectors_config=models.VectorParams(size=self.embedder.dim,
                                                                    distance=models.Distance.COSINE))
            for f in ("owner", "namespace"):
                await self.qdrant.create_payload_index(self.collection, f, models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _point_id(fact_id: str, version: int) -> str:
        return str(uuid.uuid5(NS_UUID, f"mem|{fact_id}|{version}"))

    async def _index(self, fact: dict[str, Any]) -> None:
        vec = (await asyncio.to_thread(self.embedder.embed, [f"{fact['key']}: {fact['value']}"]))[0]
        await self.qdrant.upsert(self.collection, wait=True, points=[models.PointStruct(
            id=self._point_id(str(fact["id"]), fact["version"]), vector=vec,
            payload={"fact_id": str(fact["id"]), "version": fact["version"], "owner": fact["owner_user_id"],
                     "namespace": fact["namespace"]})])

    async def _unindex(self, fact_id: str, version: int) -> None:
        await self.qdrant.delete(self.collection, points_selector=models.PointIdsList(
            points=[self._point_id(fact_id, version)]), wait=True)

    async def list(self, ident: Identity) -> list[dict[str, Any]]:
        return await self.store.all(
            "select id::text, key, value, version, updated_at::text from memory_facts where namespace=%s and "
            "owner_user_id=%s and not deleted order by key", (ident.namespace, ident.user_id))

    async def remember(self, ident: Identity, key: str, value: str) -> dict[str, Any]:
        """Create, or update when the key exists (new version). Deleted keys are revived as a new version."""
        row = await self.store.one(
            "insert into memory_facts(id,namespace,owner_user_id,tenant_id,key,value,version) "
            "values (%s,%s,%s,%s,%s,%s,1) on conflict (namespace, owner_user_id, key) do update set "
            "value=excluded.value, version=memory_facts.version+1, deleted=false, updated_at=now() "
            "returning id::text, namespace, owner_user_id, key, value, version, deleted",
            (str(uuid.uuid4()), ident.namespace, ident.user_id, ident.tenant_id, key, value))
        assert row is not None
        await self._index(row)
        if row["version"] > 1:  # best effort: old vector goes away; stale ones are filtered at read time anyway
            await self._unindex(row["id"], row["version"] - 1)
        return row

    async def update(self, ident: Identity, key: str, value: str) -> dict[str, Any] | None:
        exists = await self.store.one(
            "select 1 from memory_facts where namespace=%s and owner_user_id=%s and key=%s and not deleted",
            (ident.namespace, ident.user_id, key))
        return await self.remember(ident, key, value) if exists else None

    async def delete(self, ident: Identity, key: str, skip_vector_delete: bool = False) -> dict[str, Any] | None:
        """Tombstone in PG (source of truth). `skip_vector_delete` simulates a lagging vector index."""
        row = await self.store.one(
            "update memory_facts set deleted=true, version=version+1, updated_at=now() where namespace=%s and "
            "owner_user_id=%s and key=%s and not deleted returning id::text, key, version, deleted",
            (ident.namespace, ident.user_id, key))
        if row and not skip_vector_delete:
            await self._unindex(row["id"], row["version"] - 1)
        return row

    async def retrieve(self, ident: Identity, query: str, top_k: int, min_score: float,
                       simulate_vector_down: bool = False) -> tuple[list[MemoryHit], dict[str, Any]]:
        """Semantic search, then verification against PG. Returns hits and a trace record."""
        trace: dict[str, Any] = {"owner": ident.user_id, "candidates": [], "dropped": [], "fallback": None}
        cands: list[tuple[str, int, float]] = []
        try:
            if simulate_vector_down:
                raise ConnectionError("simulated: vector store down")
            vec = (await asyncio.to_thread(self.embedder.embed, [query]))[0]
            res = await self.qdrant.query_points(
                self.collection, query=vec, limit=top_k * 3, with_payload=True,
                query_filter=models.Filter(must=[
                    models.FieldCondition(key="owner", match=models.MatchValue(value=ident.user_id)),
                    models.FieldCondition(key="namespace", match=models.MatchValue(value=ident.namespace))]))
            cands = [(p.payload["fact_id"], p.payload["version"], float(p.score)) for p in res.points if p.payload]
        except Exception as e:  # vector store down: fall back to the source of truth (small per-user set)
            trace["fallback"] = f"pg_recent_facts ({type(e).__name__})"
            rows = await self.list(ident)
            cands = [(r["id"], r["version"], 0.0) for r in rows[:top_k]]
            min_score = -1.0
        hits: list[MemoryHit] = []
        for fact_id, version, score in cands:
            row = await self.store.one(
                "select id::text, key, value, version, deleted, owner_user_id from memory_facts where id=%s "
                "and namespace=%s", (fact_id, ident.namespace))
            reason = None
            if row is None or row["owner_user_id"] != ident.user_id:
                reason = "not_found_or_foreign"
            elif row["deleted"]:
                reason = "deleted_in_source_of_truth"
            elif row["version"] != version:
                reason = f"stale_version {version}!={row['version']}"
            elif score < min_score:
                reason = "below_min_score"
            trace["candidates"].append({"fact_id": fact_id, "version": version, "score": round(score, 4)})
            if reason:
                trace["dropped"].append({"fact_id": fact_id, "reason": reason})
                continue
            hits.append(MemoryHit(row["id"], row["key"], row["value"], row["version"], score))  # type: ignore[index]
            if len(hits) >= top_k:
                break
        return hits, trace

    async def rebuild_index(self) -> dict[str, int]:
        """Recreate the vector index from PG; deleted facts are not restored."""
        if await self.qdrant.collection_exists(self.collection):
            await self.qdrant.delete_collection(self.collection)
        await self.ensure_collection()
        rows = await self.store.all(
            "select id::text as id, namespace, owner_user_id, key, value, version from memory_facts where not deleted")
        for r in rows:
            await self._index(r)
        return {"indexed": len(rows)}
