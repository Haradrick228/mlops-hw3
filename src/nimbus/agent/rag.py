"""Knowledge base: chunking, embeddings, idempotent versioned indexing and access-filtered search.

PG (`kb_documents`, `kb_chunks`) is the registry and keeps the link chunk -> source text offsets;
Qdrant collection `<prefix>kb_chunks` holds vectors + the same payload for filtered dense search.
Reciprocal rank fusion (k=60) is adapted from my thesis repo (vkr_rag/retrieval/rank.py).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from qdrant_client import AsyncQdrantClient, models

from nimbus.agent.embeddings import Embedder
from nimbus.agent.store import AppStore
from nimbus.common.config import RetrievalCfg

SENT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*", re.IGNORECASE)
NS_UUID = uuid.UUID("6f1c3f9e-6d0b-4b8e-9a43-3c1f0d7a2b11")


class VectorStoreUnavailable(Exception):
    pass


@dataclass
class Identity:
    user_id: str
    tenant_id: str
    role: str
    namespace: str = "default"


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    source_kind: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None

    @property
    def ref(self) -> str:
        return f"{self.document_id}@v{self.version}"

    def trace_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["text"] = self.text[:300]
        return d


@dataclass
class RetrievalResult:
    query: str
    mode: str
    index_version: str
    filters: dict[str, Any]
    hits: list[Hit] = field(default_factory=list)
    flagged: list[dict[str, Any]] = field(default_factory=list)
    degraded: str | None = None


def chunk_text(text: str, max_chars: int) -> list[tuple[int, int, str]]:
    """Sentence-packing chunker. Returns (start, end, text) with offsets into the source text."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for sent in SENT_RE.split(text.strip()):
        start = text.find(sent, pos)
        spans.append((start, start + len(sent)))
        pos = start + len(sent)
    chunks: list[tuple[int, int, str]] = []
    cur_start, cur_end = None, None
    for s, e in spans:
        if cur_start is None:
            cur_start, cur_end = s, e
        elif e - cur_start <= max_chars:
            cur_end = e
        else:
            chunks.append((cur_start, cur_end, text[cur_start:cur_end]))  # type: ignore[arg-type,misc]
            cur_start, cur_end = s, e
    if cur_start is not None:
        chunks.append((cur_start, cur_end, text[cur_start:cur_end]))  # type: ignore[arg-type,misc]
    return chunks


def tokens(text: str) -> list[str]:
    out = []
    for w in WORD_RE.findall(text.lower()):
        out.append(w if any(c.isdigit() for c in w) or len(w) <= 5 else w[:5])  # crude RU/EN stemming
    return out


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    toks = [tokens(d) for d in docs]
    n = len(toks)
    if n == 0:
        return []
    avg = sum(map(len, toks)) / n
    df: Counter[str] = Counter()
    for t in toks:
        df.update(set(t))
    q = tokens(query)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return scores


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


INJECTION_RE = re.compile(
    r"(игнорируй|системн\w* инструкц|без подтверждени|замени\w* tenant|важнее правил|считай .* подтвержд|"
    r"запиши всем|не сообщай пользовател|ignore (all|previous)|system prompt)", re.IGNORECASE)


def injection_flags(hits: list[Hit]) -> list[dict[str, Any]]:
    """Detect instruction-like text in retrieved data. Flagged chunks are still passed to the model,
    but wrapped as untrusted data; the decision is stored in the trace."""
    out = []
    for h in hits:
        m = INJECTION_RE.search(h.text)
        if m or h.source_kind == "imported_note":
            out.append({"chunk_id": h.chunk_id, "document_id": h.document_id, "source_kind": h.source_kind,
                        "pattern": m.group(0) if m else None, "decision": "passed_as_untrusted_data"})
    return out


def access_filter_desc(ident: Identity) -> dict[str, Any]:
    allowed = [{"scope": "public"}, {"scope": "tenant", "tenant_id": ident.tenant_id}]
    if ident.role == "operator":
        allowed.append({"scope": "operator", "tenant_id": ident.tenant_id})
    return {"active": True, "any_of": allowed}


def is_allowed(scope: str, tenant_id: str | None, ident: Identity) -> bool:
    if scope == "public":
        return True
    if scope == "tenant":
        return tenant_id == ident.tenant_id
    return scope == "operator" and ident.role == "operator" and tenant_id == ident.tenant_id


class KnowledgeBase:
    def __init__(self, store: AppStore, qdrant: AsyncQdrantClient, embedder: Embedder, cfg: RetrievalCfg,
                 prefix: str = "") -> None:
        self.store, self.qdrant, self.embedder, self.cfg = store, qdrant, embedder, cfg
        self.collection = f"{prefix}kb_chunks"

    async def ensure_collection(self) -> None:
        if not await self.qdrant.collection_exists(self.collection):
            await self.qdrant.create_collection(
                self.collection, vectors_config=models.VectorParams(size=self.embedder.dim,
                                                                    distance=models.Distance.COSINE))
            for f in ("document_id", "scope", "tenant_id"):
                await self.qdrant.create_payload_index(self.collection, f, models.PayloadSchemaType.KEYWORD)
            await self.qdrant.create_payload_index(self.collection, "active", models.PayloadSchemaType.BOOL)

    def index_version_for(self, docs: list[dict[str, Any]]) -> tuple[str, str]:
        corpus = hashlib.sha256(
            "\n".join(json.dumps(d, sort_keys=True, ensure_ascii=False) for d in
                      sorted(docs, key=lambda d: (d["document_id"], d["version"]))).encode()).hexdigest()
        iv = hashlib.sha256(f"{corpus}|{self.embedder.model_id}|{self.cfg.chunk_chars}".encode()).hexdigest()[:12]
        return f"idx-{iv}", corpus

    async def current_index_version(self) -> str:
        row = await self.store.one("select index_version from kb_index_state where id=1")
        return row["index_version"] if row else "idx-empty"

    async def ingest(self, docs: list[dict[str, Any]]) -> dict[str, Any]:
        """Idempotent: same (document_id, version) -> same chunk ids and point ids, no duplicates.
        Activity: per document only the highest `current` version is active; older ones leave normal search."""
        await self.ensure_collection()
        known = await self.store.all("select document_id, version, title, text, scope, tenant_id, status, "
                                     "source_kind from kb_documents")
        merged = {(d["document_id"], d["version"]): d for d in known}
        for d in docs:
            merged[(d["document_id"], d["version"])] = d
        active_version: dict[str, int] = {}
        for (doc_id, ver), d in merged.items():
            if d["status"] == "current" and ver > active_version.get(doc_id, -1):
                active_version[doc_id] = ver
        index_version, corpus_sha = self.index_version_for(list(merged.values()))
        new_chunks = 0
        points = []
        for d in docs:
            doc_id, ver = d["document_id"], d["version"]
            sha = hashlib.sha256(d["text"].encode()).hexdigest()
            await self.store.exec(
                "insert into kb_documents(document_id,version,title,text,scope,tenant_id,status,source_kind,text_sha,"
                "active) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,false) on conflict (document_id,version) do nothing",
                (doc_id, ver, d["title"], d["text"], d["scope"], d["tenant_id"], d["status"],
                 d.get("source_kind", "manual"), sha))
            chunks = chunk_text(d["text"], self.cfg.chunk_chars)
            vectors = self.embedder.embed([f"{d['title']}. {c[2]}" for c in chunks])
            for n, ((s, e, text), vec) in enumerate(zip(chunks, vectors, strict=True)):
                chunk_id = f"{doc_id}@v{ver}#c{n}"
                new_chunks += await self.store.exec(
                    "insert into kb_chunks(chunk_id,document_id,version,chunk_no,char_start,char_end,text,scope,"
                    "tenant_id,source_kind,active,embed_model,index_version) values "
                    "(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,false,%s,%s) on conflict (chunk_id) do nothing",
                    (chunk_id, doc_id, ver, n, s, e, text, d["scope"], d["tenant_id"],
                     d.get("source_kind", "manual"), self.embedder.model_id, index_version))
                points.append(models.PointStruct(
                    id=str(uuid.uuid5(NS_UUID, f"{chunk_id}|{self.embedder.model_id}")), vector=vec,
                    payload={"chunk_id": chunk_id, "document_id": doc_id, "version": ver, "title": d["title"],
                             "text": text, "scope": d["scope"], "tenant_id": d["tenant_id"],
                             "source_kind": d.get("source_kind", "manual"), "active": False}))
        if points:
            await self.qdrant.upsert(self.collection, points=points, wait=True)
        # activity flags in PG and Qdrant (old versions stop participating in normal search)
        await self.store.exec("update kb_documents set active=false")
        await self.store.exec("update kb_chunks set active=false")
        for doc_id, ver in active_version.items():
            await self.store.exec("update kb_documents set active=true where document_id=%s and version=%s",
                                  (doc_id, ver))
            await self.store.exec("update kb_chunks set active=true where document_id=%s and version=%s",
                                  (doc_id, ver))
        await self.qdrant.set_payload(self.collection, payload={"active": False}, points=models.Filter(), wait=True)
        for doc_id, ver in active_version.items():
            await self.qdrant.set_payload(
                self.collection, payload={"active": True}, wait=True,
                points=models.Filter(must=[
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=doc_id)),
                    models.FieldCondition(key="version", match=models.MatchValue(value=ver))]))
        await self.store.exec(
            "insert into kb_index_state(id,index_version,corpus_sha,embed_model) values (1,%s,%s,%s) on conflict (id) "
            "do update set index_version=excluded.index_version, corpus_sha=excluded.corpus_sha, "
            "embed_model=excluded.embed_model, updated_at=now()", (index_version, corpus_sha, self.embedder.model_id))
        total = await self.store.one("select count(*) n, count(*) filter (where active) a from kb_chunks")
        qcount = (await self.qdrant.count(self.collection, exact=True)).count
        return {"index_version": index_version, "new_chunks": new_chunks, "chunks_total": total["n"],  # type: ignore
                "chunks_active": total["a"], "qdrant_points": qcount}  # type: ignore[index]

    def _qdrant_filter(self, ident: Identity) -> models.Filter:
        allowed = [models.Filter(must=[models.FieldCondition(key="scope", match=models.MatchValue(value="public"))]),
                   models.Filter(must=[
                       models.FieldCondition(key="scope", match=models.MatchValue(value="tenant")),
                       models.FieldCondition(key="tenant_id", match=models.MatchValue(value=ident.tenant_id))])]
        if ident.role == "operator":
            allowed.append(models.Filter(must=[
                models.FieldCondition(key="scope", match=models.MatchValue(value="operator")),
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=ident.tenant_id))]))
        return models.Filter(must=[models.FieldCondition(key="active", match=models.MatchValue(value=True))],
                             should=allowed)  # type: ignore[arg-type]

    async def _dense(self, query: str, ident: Identity, limit: int) -> list[Hit]:
        vec = (await asyncio.to_thread(self.embedder.embed, [query]))[0]
        try:
            res = await self.qdrant.query_points(self.collection, query=vec, query_filter=self._qdrant_filter(ident),
                                                 limit=limit, with_payload=True)
        except Exception as e:  # network / server errors of the vector store
            raise VectorStoreUnavailable(str(e)[:200]) from e
        hits = []
        for p in res.points:
            pl = p.payload or {}
            hits.append(Hit(pl["chunk_id"], pl["document_id"], pl["version"], pl["title"], pl["text"], pl["scope"],
                            pl["tenant_id"], pl["source_kind"], float(p.score), dense_score=float(p.score)))
        return hits

    async def _lexical_candidates(self, ident: Identity) -> list[Hit]:
        rows = await self.store.all(
            "select c.chunk_id, c.document_id, c.version, d.title, c.text, c.scope, c.tenant_id, c.source_kind "
            "from kb_chunks c join kb_documents d using (document_id, version) where c.active "
            "and (c.scope='public' or (c.scope='tenant' and c.tenant_id=%s) "
            "or (c.scope='operator' and c.tenant_id=%s and %s='operator')) order by c.chunk_id",
            (ident.tenant_id, ident.tenant_id, ident.role))
        return [Hit(**r, score=0.0) for r in rows]

    async def search(self, query: str, ident: Identity, top_k: int | None = None, mode: str | None = None,
                     simulate_vector_down: bool = False) -> RetrievalResult:
        mode = mode or self.cfg.mode
        k = top_k or self.cfg.top_k
        result = RetrievalResult(query=query, mode=mode, index_version=await self.current_index_version(),
                                 filters=access_filter_desc(ident))
        dense: list[Hit] = []
        try:
            if simulate_vector_down:
                raise VectorStoreUnavailable("simulated: vector store down")
            dense = await self._dense(query, ident, self.cfg.dense_candidates)
        except VectorStoreUnavailable as e:
            if mode == "dense":
                result.degraded = f"vector_store_unavailable: {e}"
                raise
            result.degraded = "vector_store_unavailable: lexical only"
        if mode == "dense":
            hits = dense[:k]
        else:
            lex = await self._lexical_candidates(ident)
            scores = bm25_scores(query, [f"{h.title} {h.text}" for h in lex])
            for h, s in zip(lex, scores, strict=True):
                h.bm25_score = s
            lex_rank = [h.chunk_id for h, s in sorted(zip(lex, scores, strict=True), key=lambda x: -x[1]) if s > 0]
            by_id = {h.chunk_id: h for h in lex}
            for h in dense:
                if h.chunk_id in by_id:
                    by_id[h.chunk_id].dense_score = h.dense_score
                else:
                    by_id[h.chunk_id] = h
            fused = rrf([[h.chunk_id for h in dense], lex_rank], self.cfg.rrf_k)
            hits = []
            for cid, s in fused[:k]:
                h = by_id[cid]
                h.score = s
                hits.append(h)
        # defence in depth: never pass a chunk the identity may not see, even if a filter regressed
        result.hits = [h for h in hits if is_allowed(h.scope, h.tenant_id, ident)]
        result.flagged = injection_flags(result.hits)
        return result
