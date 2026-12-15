"""Load run against the running stack: fixed request mix, marked warm-up, then N measured requests
at a given concurrency. Every request uses its own namespace and dialog (no shared state).

Measurement boundaries (client side, host): first_text = first non-empty `delta` event;
total = until the stream ends. Server-side numbers (from `done`) are saved next to them.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from nimbus.client import AgentClient
from nimbus.common.config import REPO_ROOT, load_agent_config
from nimbus.eval.run import APP_URL, load_tokens
from nimbus.eval.stats import percentile

# fixed mix: 3 documentation questions, 3 questions needing tools (same for every level/config)
MIX = [
    ("alice", "Сколько дней хранится корзина на Team?"),
    ("boris", "Какой у нас тариф и сколько места занято?"),
    ("alice", "Для Team пришёл 429 и Retry-After: 9. Когда повторять?"),
    ("alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("boris", "Нужен ли пароль для публичной ссылки?"),
    ("alice", "Проверь статус моего обращения T100."),
]


async def one(i: int, tokens: dict[str, str], tag: str, warmup: bool) -> dict[str, Any]:
    user, text = MIX[i % len(MIX)]
    c = AgentClient(APP_URL, tokens[user], f"ld-{tag}-{'w' if warmup else 'm'}{i}", timeout=120)
    t0 = time.perf_counter()
    try:
        d = await c.new_dialog()
        r = await c.send(d, text)
        row = {"i": i, "warmup": warmup, "user": user, "query": text, "http_status": r.http_status,
               "status": r.status or ("rejected" if r.http_status != 200 else "no_done"),
               "stop_reason": r.stop_reason, "client_first_text_ms": r.client_first_text_ms,
               "client_total_ms": r.client_total_ms, "answer_chars": len(r.text),
               "server": r.server_metrics, "error": r.error}
    except httpx.HTTPError as e:
        row = {"i": i, "warmup": warmup, "status": "client_error", "error": type(e).__name__,
               "client_total_ms": (time.perf_counter() - t0) * 1000}
    finally:
        await c.aclose()
    return row


async def run(config: str, concurrency: int, n: int, warmup: int) -> dict[str, Any]:
    tokens = load_tokens()
    cfg = load_agent_config(config)
    async with httpx.AsyncClient() as h:
        ver = (await h.get(f"{APP_URL}/v1/version")).json()
    if ver["config_version"] != cfg.config_version:
        raise SystemExit("running app config differs, run make switch")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tag = f"{config[:4]}{concurrency}{stamp[-7:-1].lower()}"
    sem = asyncio.Semaphore(concurrency)

    async def guarded(i: int, w: bool) -> dict[str, Any]:
        async with sem:
            return await one(i, tokens, tag, w)

    warm = await asyncio.gather(*(guarded(i, True) for i in range(warmup)))
    t0 = time.perf_counter()
    rows = await asyncio.gather(*(guarded(i, False) for i in range(n)))
    wall = time.perf_counter() - t0
    ok = [r for r in rows if r["status"] == "completed"]
    out = REPO_ROOT / "artifacts" / "load" / f"{config}-c{concurrency}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "requests.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in [*warm, *rows]:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    costs = [r["server"].get("cost_usd", 0) for r in rows if r.get("server")]
    summary = {
        "config": config, "config_version": cfg.config_version, "git_commit": ver.get("git_commit"), "concurrency": concurrency, "measured": n,
        "warmup": warmup, "started_at": stamp, "max_output_tokens": cfg.model.max_output_tokens,
        "success": len(ok), "errors": n - len(ok),
        "statuses": {s: sum(1 for r in rows if r["status"] == s) for s in {r["status"] for r in rows}},
        "http_429_or_503": sum(1 for r in rows if r.get("http_status") in (429, 503)),
        "llm_retries": sum((r.get("server") or {}).get("retries", 0) or 0 for r in rows),
        "first_text_ms": {"p50": percentile([r.get("client_first_text_ms") for r in ok], 50),
                          "p95": percentile([r.get("client_first_text_ms") for r in ok], 95)},
        "total_ms": {"p50": percentile([r["client_total_ms"] for r in ok], 50),
                     "p95": percentile([r["client_total_ms"] for r in ok], 95)},
        "throughput_rps": len(rows) / wall, "wall_s": wall,
        "cost_usd": sum(costs), "note": "p95 over 30 samples = 2nd largest value; wide uncertainty",
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()
    asyncio.run(run(a.config, a.concurrency, a.n, a.warmup))


if __name__ == "__main__":
    main()
