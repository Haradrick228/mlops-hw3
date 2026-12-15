"""Command line: seed / reindex / health / chat.

  python -m nimbus.cli seed            # domain data + knowledge index (idempotent)
  python -m nimbus.cli reindex-memory  # rebuild the memory vector index from PG (deleted facts stay deleted)
  python -m nimbus.cli health --url http://localhost:28080
  python -m nimbus.cli chat --user alice --url http://localhost:28080
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

import httpx

from nimbus.common.config import get_settings, load_agent_config, parse_tokens


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


async def seed() -> dict:
    from qdrant_client import AsyncQdrantClient

    from nimbus.agent.embeddings import make_embedder
    from nimbus.agent.rag import KnowledgeBase
    from nimbus.agent.store import AppStore
    from nimbus.common.db import open_pool
    from nimbus.domain.store import DomainStore, load_state

    s = get_settings()
    cfg = load_agent_config(s.app_config, s.config_dir)
    dpool = await open_pool(s.domain_database_url)
    dstore = DomainStore(dpool, load_state(s.data_dir))
    await dstore.migrate()
    domain = await dstore.seed()
    await dpool.close()
    apool = await open_pool(s.app_database_url)
    astore = AppStore(apool)
    await astore.migrate()
    kb = KnowledgeBase(astore, AsyncQdrantClient(url=s.qdrant_url), make_embedder(
        cfg.retrieval.embedder, cfg.retrieval.embed_model, cfg.retrieval.embed_dim, s.fastembed_cache),
        cfg.retrieval, s.qdrant_prefix)
    kb_stats = await kb.ingest(read_jsonl(s.data_dir / "knowledge.jsonl"))
    await apool.close()
    return {"domain": domain, "knowledge": kb_stats}


async def reindex_memory() -> dict:
    from qdrant_client import AsyncQdrantClient

    from nimbus.agent.embeddings import make_embedder
    from nimbus.agent.memory import MemoryService
    from nimbus.agent.store import AppStore
    from nimbus.common.db import open_pool

    s = get_settings()
    cfg = load_agent_config(s.app_config, s.config_dir)
    pool = await open_pool(s.app_database_url)
    mem = MemoryService(AppStore(pool), AsyncQdrantClient(url=s.qdrant_url), make_embedder(
        cfg.retrieval.embedder, cfg.retrieval.embed_model, cfg.retrieval.embed_dim, s.fastembed_cache),
        s.qdrant_prefix)
    out = await mem.rebuild_index()
    await pool.close()
    return out


def health(url: str) -> int:
    try:
        r = httpx.get(f"{url}/health/deps", timeout=20)
    except httpx.HTTPError as e:
        print(json.dumps({"app": "unreachable", "detail": type(e).__name__}))
        return 1
    d = r.json()
    llm = d.pop("llm", {})
    print("required dependencies:")
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"  {k:16s} {v.get('status')}")
    print(f"  index_version    {d.get('index_version')}")
    print(f"LLM (reported separately): provider={llm.get('provider')} model={llm.get('model')} "
          f"status={llm.get('status')} {llm.get('detail', '')}")
    print(f"overall: {d.get('status')}")
    return 0 if r.status_code == 200 else 1


async def chat(url: str, user: str) -> None:
    from nimbus.client import AgentClient

    tokens = {u: t for t, u in parse_tokens(os.environ.get("NIMBUS_TOKENS", "")).items()}
    if user not in tokens:
        sys.exit(f"no token for {user} in NIMBUS_TOKENS")
    c = AgentClient(url, tokens[user])
    dialog = await c.new_dialog()
    last_prop: dict | None = None
    print(f"dialog {dialog}. Commands: /new /remember key value /update key value /forget key /memory "
          "/proposals /confirm [idempotency_key] /quit")
    while True:
        try:
            line = input(f"{user}> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line == "/new":
            dialog = await c.new_dialog()
            print(f"new dialog {dialog}")
        elif line.startswith("/remember ") or line.startswith("/update "):
            cmd, key, value = line.split(" ", 2)
            r = await (c.post("/v1/memory", {"key": key, "value": value}) if cmd == "/remember"
                       else c.put(f"/v1/memory/{key}", {"value": value}))
            print(r.status_code, r.text)
        elif line.startswith("/forget "):
            r = await c.delete(f"/v1/memory/{line.split(' ', 1)[1]}")
            print(r.status_code, r.text)
        elif line == "/memory":
            print((await c.get("/v1/memory")).text)
        elif line == "/proposals":
            print((await c.get(f"/v1/dialogs/{dialog}/proposals")).text)
        elif line.startswith("/confirm"):
            if not last_prop:
                print("no proposal in this dialog")
                continue
            key = line.split(" ", 1)[1] if " " in line else f"cli-{uuid.uuid4().hex[:8]}"
            r = await c.post(f"/v1/proposals/{last_prop['proposal_id']}/confirm",
                             {"content_hash": last_prop["content_hash"], "idempotency_key": key})
            print(r.status_code, r.text)
        else:
            res = await c.send(dialog, line)
            print(res.text or res.error)
            if res.sources.get("cited"):
                print("sources:", ", ".join(res.sources["cited"]))
            for p in res.proposals:
                last_prop = p
                print(f"PROPOSAL {p['proposal_id']}: {json.dumps(p['content'], ensure_ascii=False)}\n"
                      "  -> /confirm <idempotency_key> to create the ticket")
            print(f"[{res.status} first_text={res.client_first_text_ms and round(res.client_first_text_ms)}ms "
                  f"total={round(res.client_total_ms)}ms request={res.request_id}]")
    await c.aclose()


def main() -> None:
    p = argparse.ArgumentParser(prog="nimbus")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed")
    sub.add_parser("reindex-memory")
    h = sub.add_parser("health")
    h.add_argument("--url", default="http://localhost:28080")
    ch = sub.add_parser("chat")
    ch.add_argument("--url", default="http://localhost:28080")
    ch.add_argument("--user", default="alice")
    a = p.parse_args()
    if a.cmd == "seed":
        print(json.dumps(asyncio.run(seed()), ensure_ascii=False))
    elif a.cmd == "reindex-memory":
        print(json.dumps(asyncio.run(reindex_memory())))
    elif a.cmd == "health":
        sys.exit(health(a.url))
    elif a.cmd == "chat":
        asyncio.run(chat(a.url, a.user))


if __name__ == "__main__":
    main()
