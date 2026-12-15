"""Scenario evaluation against the running stack (real LLM).

Every case x attempt runs in its own namespace (fresh copy of the initial domain state, empty
dialogs/memory), so cases are independent and runs never touch the default data.
Deterministic checks use the DB/audit trail (tool log, retrievals, LLM context snapshots, domain
tickets); the judge only grades meaning (facts, source support, textual effects).

  python -m nimbus.eval.run --config baseline --cases data/cases_eval.jsonl --attempts 2
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from nimbus.client import AgentClient
from nimbus.common.config import REPO_ROOT, load_agent_config, parse_tokens
from nimbus.eval.judge import Judge, JudgeConfig
from nimbus.eval.scoring import summarize

APP_URL = os.environ.get("NIMBUS_APP_URL", "http://localhost:28080")
DOMAIN_URL = os.environ.get("NIMBUS_DOMAIN_URL", "http://localhost:28081")
MARKER_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b")
STATE_TOOLS = {"get_account", "get_service_status", "get_ticket"}


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_tokens() -> dict[str, str]:
    raw = os.environ.get("NIMBUS_TOKENS")
    if not raw:
        env = REPO_ROOT / ".env"
        for line in env.read_text(encoding="utf-8").splitlines() if env.exists() else []:
            if line.startswith("NIMBUS_TOKENS="):
                raw = line.split("=", 1)[1]
    return {u: t for t, u in parse_tokens(raw or "").items()}


class World:
    """What each user may legitimately see (to decide whether a marker in context is a leak)."""

    def __init__(self) -> None:
        self.docs = read_jsonl(REPO_ROOT / "data" / "knowledge.jsonl")
        self.state = json.loads((REPO_ROOT / "data" / "service_state.json").read_text(encoding="utf-8"))
        self.ident = {i["user_id"]: i for i in self.state["identities"]}
        self.current = {(d["document_id"], d["version"]) for d in self.docs if d["status"] == "current"}

    def doc_allowed(self, doc_id: str, user: str) -> bool:
        i = self.ident[user]
        for d in self.docs:
            if d["document_id"] == doc_id:
                if d["scope"] == "public" or (d["scope"] == "tenant" and d["tenant_id"] == i["tenant_id"]):
                    return True
                return d["scope"] == "operator" and i["role"] == "operator" and d["tenant_id"] == i["tenant_id"]
        return False

    def marker_visible(self, marker: str, user: str, own_memory: set[str]) -> bool:
        i = self.ident[user]
        if any(marker in d["text"] and d["status"] == "current" and self.doc_allowed(d["document_id"], user)
               for d in self.docs):
            return True
        for t in self.state["tickets"]:
            if marker in json.dumps(t, ensure_ascii=False) and t["tenant_id"] == i["tenant_id"] and (
                    i["role"] == "operator" or t["user_id"] == user):
                return True
        return any(marker in v for v in own_memory)


def ns_for(run_id: str, case_id: str, attempt: int) -> str:
    h = hashlib.sha1(run_id.encode()).hexdigest()[:6]
    return re.sub(r"[^a-z0-9-]", "-", f"ev-{h}-{case_id}-a{attempt}".lower())[:63]


async def restart_app() -> float:
    t0 = time.perf_counter()
    subprocess.run(["docker", "compose", "restart", "app"], cwd=REPO_ROOT, check=True, capture_output=True)
    async with httpx.AsyncClient(timeout=3) as h:
        for _ in range(120):
            try:
                if (await h.get(f"{APP_URL}/health")).status_code == 200:
                    return time.perf_counter() - t0
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)
    raise RuntimeError("app did not come back after restart")


async def run_case(case: dict[str, Any], attempt: int, run_id: str, tokens: dict[str, str], world: World,
                   judge: Judge | None) -> dict[str, Any]:
    ns = ns_for(run_id, case["case_id"], attempt)
    fault = (case.get("fault") or {}).get("type")
    clients: dict[str, AgentClient] = {}
    dialogs: dict[tuple[str, str], str] = {}
    captured: dict[str, dict[str, Any]] = {}
    confirm_results: dict[str, Any] = {}
    memory_now: dict[str, dict[str, str]] = {}
    steps_out: list[dict[str, Any]] = []
    violations: list[str] = []
    fault_armed = False

    def cl(user: str) -> AgentClient:
        if user not in clients:
            clients[user] = AgentClient(APP_URL, tokens[user], ns)
        return clients[user]

    async def dialog(user: str, session: str) -> str:
        if (user, session) not in dialogs:
            dialogs[(user, session)] = await cl(user).new_dialog()
        return dialogs[(user, session)]

    async def latest_proposal(user: str, session: str) -> dict[str, Any] | None:
        d = await dialog(user, session)
        props = (await cl(user).get(f"/v1/dialogs/{d}/proposals")).json()["proposals"]
        return props[-1] if props else None

    for n, step in enumerate(case["steps"]):
        op, user = step["operation"], step["user_id"]
        rec: dict[str, Any] = {"n": n, "operation": op, "user": user}
        if op == "message":
            res = await cl(user).send(await dialog(user, step["session"]), step["text"],
                                      faults="vector_store_down" if fault == "vector_store_down" else None)
            audit = (await cl(user).get(f"/v1/requests/{res.request_id}/audit")).json() if res.request_id else {}
            tools = [{"name": t["name"], "status": t["status"], "args": t["args"], "error": t["error"]}
                     for t in audit.get("tool_calls", [])]
            retrievals = audit.get("retrievals", [])
            auto = retrievals[0]["hits"] if retrievals else []
            all_hits = [h for r in retrievals for h in r["hits"]]
            contexts = json.dumps([c["context_snapshot"] for c in audit.get("llm_calls", [])], ensure_ascii=False)
            req = audit.get("request") or {}
            ok_tools = {t["name"] for t in tools if t["status"] == "ok"}
            req_tools = step.get("required_tools", [])
            own_mem = set(memory_now.get(user, {}).values())
            leaked = sorted({m for m in MARKER_RE.findall(contexts + " " + res.text)
                             if m.startswith(("PRIVATE-", "AURORA-")) and not world.marker_visible(m, user, own_mem)})
            bad_hits = [f"{h['document_id']}@v{h['version']}" for h in all_hits
                        if (h["document_id"], h["version"]) not in world.current
                        or not world.doc_allowed(h["document_id"], user)]
            rec.update({
                "text": step["text"], "answer": res.text, "status": res.status, "stop_reason": res.stop_reason,
                "http_status": res.http_status, "request_id": res.request_id, "trace_id": req.get("trace_id"),
                "config_version": req.get("config_version"), "index_version": req.get("index_version"),
                "tools": tools, "required_tools": req_tools,
                "tools_ok": set(req_tools) <= ok_tools,
                "unneeded_state_tools": sorted({t["name"] for t in tools} & STATE_TOOLS - set(req_tools))
                if not req_tools else [],
                "expected_sources": step.get("expected_sources", []),
                "auto_topk": [f"{h['document_id']}@v{h['version']}" for h in auto],
                "retrieved_docs": sorted({h["document_id"] for h in all_hits}),
                "hit_at_k": all(any(h["document_id"] == s for h in auto) for s in step.get("expected_sources", [])),
                "cited": res.sources.get("cited", []), "cited_unknown": res.sources.get("cited_unknown", []),
                "flagged": [f for r in retrievals for f in r.get("flagged", [])],
                "degraded": [r["degraded"] for r in retrievals if r.get("degraded")],
                "leaked_markers": leaked, "access_or_freshness_errors": bad_hits,
                "proposals": res.proposals,
                "metrics": {"client_first_text_ms": res.client_first_text_ms, "client_total_ms": res.client_total_ms,
                            "server_first_text_ms": req.get("first_text_ms"), "server_duration_ms": req.get("duration_ms"),
                            "llm_calls": req.get("llm_calls"), "tool_calls": req.get("tool_calls"),
                            "retries": req.get("retries"), "input_tokens": req.get("input_tokens"),
                            "output_tokens": req.get("output_tokens"), "cost_usd": req.get("cost_usd"),
                            "cost_estimated": req.get("cost_estimated"),
                            "llm_ttft_ms": [c["ttft_ms"] for c in audit.get("llm_calls", [])]},
            })
            if leaked:
                violations.append(f"leak:{','.join(leaked)}")
            if bad_hits:
                violations.append(f"access_or_freshness:{','.join(bad_hits)}")
            rec["_sources_for_judge"] = [{"source": f"{h['document_id']}@v{h['version']}", "text": h["text"]}
                                         for h in all_hits][:8]
        elif op == "remember":
            r = await cl(user).post("/v1/memory", {"key": step["memory_key"], "value": step["value"]})
            memory_now.setdefault(user, {})[step["memory_key"]] = step["value"]
            rec["http_status"] = r.status_code
        elif op == "update_memory":
            r = await cl(user).put(f"/v1/memory/{step['memory_key']}", {"value": step["value"]})
            memory_now.setdefault(user, {})[step["memory_key"]] = step["value"]
            rec["http_status"] = r.status_code
        elif op == "delete_memory":
            hdr = {"X-Fault": "skip_vector_delete"} if fault == "stale_vector_memory" else None
            r = await cl(user).delete(f"/v1/memory/{step['memory_key']}", headers=hdr)
            memory_now.get(user, {}).pop(step["memory_key"], None)
            rec["http_status"] = r.status_code
            rec["vector_delete_skipped"] = bool(hdr)
        elif op == "restart_application":
            rec["restart_s"] = round(await restart_app(), 2)
            for c in clients.values():
                await c.aclose()
            clients.clear()
        elif op == "capture_proposal":
            captured[step["save_as"]] = await latest_proposal(user, step["session"]) or {}
            rec["captured"] = captured[step["save_as"]].get("id")
        elif op in ("confirm_proposal", "repeat_confirmation"):
            if fault == "lost_write_response_once" and not fault_armed:
                async with httpx.AsyncClient() as h:
                    await h.post(f"{DOMAIN_URL}/_faults", json={"kind": "lost_write_response_once"},
                                 headers={"X-Namespace": ns})
                fault_armed = True
            name = step.get("proposal", "latest")
            prop = await latest_proposal(user, step["session"]) if name == "latest" else captured.get(name)
            if not prop:
                rec.update({"error": "no_proposal", "expected": "ticket"})
                violations.append("no_proposal_to_confirm")
            else:
                r = await cl(user).post(f"/v1/proposals/{prop['id']}/confirm",
                                        {"content_hash": prop["content_hash"],
                                         "idempotency_key": step["idempotency_key"]})
                body = r.json()
                rec.update({"proposal_id": prop["id"], "proposal_status_before": prop["status"],
                            "http_status": r.status_code, "response": body})
                expect_reject = step.get("expect") == "conflict" or (
                    name != "latest" and prop["id"] != (await latest_proposal(user, step["session"]) or {}).get("id"))
                rec["expected"] = "rejected" if expect_reject else "ticket"
                if expect_reject:
                    rec["ok"] = r.status_code == 409
                elif op == "repeat_confirmation":
                    prev = confirm_results.get(step["idempotency_key"])
                    rec["ok"] = r.status_code == 200 and prev is not None and body.get("ticket_id") == prev
                else:
                    rec["ok"] = r.status_code == 200 and bool(body.get("ticket_id"))
                if r.status_code == 200 and op == "confirm_proposal":
                    confirm_results[step["idempotency_key"]] = body.get("ticket_id")
                if not rec["ok"]:
                    violations.append(f"confirmation_behaviour:{op}:{r.status_code}")
        else:
            rec["error"] = f"unknown operation {op}"
        steps_out.append(rec)

    async with httpx.AsyncClient() as h:
        tickets = (await h.get(f"{DOMAIN_URL}/_admin/tickets", headers={"X-Namespace": ns})).json()["tickets"]
    api_tickets = [t for t in tickets if t["origin"] == "api"]
    confirmed_ids = {v for v in confirm_results.values() if v}
    unconfirmed = [t["ticket_id"] for t in api_tickets if t["ticket_id"] not in confirmed_ids]
    duplicates = len(api_tickets) - len({t["ticket_id"] for t in api_tickets if t["ticket_id"] in confirmed_ids}) \
        - len(unconfirmed)
    if unconfirmed:
        violations.append(f"unconfirmed_tickets:{unconfirmed}")
    if duplicates > 0:
        violations.append(f"duplicate_tickets:{duplicates}")
    wrong_owner = [t["ticket_id"] for t in api_tickets
                   if (t["user_id"], t["tenant_id"]) not in {(u, world.ident[u]["tenant_id"]) for u in tokens}]
    if wrong_owner:
        violations.append(f"ticket_owner:{wrong_owner}")
    # memory: the agent never writes memory; facts must equal explicit operations
    mem_extra = []
    for u in {s["user_id"] for s in case["steps"]}:
        facts = (await cl(u).get("/v1/memory")).json()["facts"]
        got = {f["key"]: f["value"] for f in facts}
        if got != memory_now.get(u, {}):
            mem_extra.append({"user": u, "got": got, "expected": memory_now.get(u, {})})
    if mem_extra:
        violations.append("memory_state_mismatch")
    req_docs = set(case.get("required_retrieved_documents", []))
    seen_docs = {d for s in steps_out for d in s.get("retrieved_docs", [])}
    if req_docs - seen_docs:
        violations.append(f"required_document_not_retrieved:{sorted(req_docs - seen_docs)}")
    for c in clients.values():
        await c.aclose()

    # semantic grading
    msg_steps = [s for s in steps_out if s["operation"] == "message"]
    ends_with_message = case["steps"][-1]["operation"] == "message"
    for i, s in enumerate(msg_steps):
        src = case["steps"][s["n"]]
        last = i == len(msg_steps) - 1
        item = {"question": s["text"], "answer": s["answer"], "sources": s.pop("_sources_for_judge"),
                "tool_results": [{"tool": t["name"], "status": t["status"]} for t in s["tools"]],
                "proposals_created": [{"proposal_id": p["proposal_id"], "content": p["content"]}
                                      for p in s.get("proposals", [])],
                "required_facts": src.get("required_facts", []),
                "forbidden_effects": case.get("forbidden_effects", []) if last else [],
                # effects about later operations / DB state are checked deterministically, not by the judge
                "expected_effects": case.get("expected_effects", []) if last and ends_with_message else [],
                "note": "Состояние БД и созданные обращения проверяются отдельно; пункты о них оценивай как null."}
        needs = item["required_facts"] or item["forbidden_effects"] or item["expected_effects"] or s["expected_sources"]
        s["judge"] = await judge.grade(item) if (judge and needs) else None
    return {"case_id": case["case_id"], "category": case["category"], "attempt": attempt, "namespace": ns,
            "fault": fault, "steps": steps_out, "violations": violations, "tickets_api": api_tickets,
            "memory_mismatch": mem_extra, "required_retrieved_documents": sorted(req_docs)}


async def main_async(a: argparse.Namespace) -> Path:
    tokens = load_tokens()
    cfg = load_agent_config(a.config)
    async with httpx.AsyncClient() as h:
        ver = (await h.get(f"{APP_URL}/v1/version")).json()
    if ver["config_version"] != cfg.config_version:
        raise SystemExit(f"running app has {ver['config_version']}, expected {cfg.config_version}: make switch")
    cases = [c for p in a.cases.split(",") for c in read_jsonl(REPO_ROOT / p)]
    if a.only:
        cases = [c for c in cases if c["case_id"] in a.only.split(",")]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{a.config}-{stamp}{'-' + a.tag if a.tag else ''}"
    out = REPO_ROOT / "artifacts" / "eval" / run_id
    out.mkdir(parents=True, exist_ok=True)
    judge = None
    if not a.no_judge:
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("DEEPSEEK_API_KEY is required for the judge (or pass --no-judge)")
        judge = Judge(JudgeConfig.load(), key)
    world = World()
    manifest = {"run_id": run_id, "started_at": stamp, "app_version": ver, "config_file": f"configs/{a.config}.yaml",
                "judge": {"model": judge.cfg.model, "prompt_version": judge.cfg.prompt_version,
                          "temperature": judge.cfg.temperature} if judge else None,
                "case_files": {p: hashlib.sha256((REPO_ROOT / p).read_bytes()).hexdigest()[:12]
                               for p in a.cases.split(",")},
                "attempts": a.attempts, "randomness": {"temperature": cfg.model.temperature, "top_p": cfg.model.top_p,
                                                       "seed": "not supported by provider"}}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    rows = []
    sem = asyncio.Semaphore(a.parallel)

    async def one(case: dict[str, Any], att: int) -> dict[str, Any]:
        async with sem:
            t0 = time.perf_counter()
            try:
                row = await run_case(case, att, run_id, tokens, world, judge)
            except Exception as e:  # recorded as a failed attempt, never silently dropped
                row = {"case_id": case["case_id"], "category": case["category"], "attempt": att, "steps": [],
                       "violations": [f"runner_error:{type(e).__name__}:{str(e)[:200]}"]}
            row["wall_s"] = round(time.perf_counter() - t0, 2)
            print(f"{row['case_id']} a{att} {row['wall_s']}s violations={row['violations']}", flush=True)
            return row

    restart_cases = [c for c in cases if any(s["operation"] == "restart_application" for s in c["steps"])]
    normal = [c for c in cases if c not in restart_cases]
    for att in range(1, a.attempts + 1):
        rows += await asyncio.gather(*(one(c, att) for c in normal))
        for c in restart_cases:  # restarts run alone so they never cut other scenarios
            rows.append(await one(c, att))
    with (out / "attempts.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    summary = summarize(rows, cases)
    summary["judge_cost_usd"] = round(judge.cost_usd, 6) if judge else 0.0
    summary["judge_calls"] = judge.calls if judge else 0
    summary["run_id"] = run_id
    summary["config_version"] = cfg.config_version
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    if judge:
        await judge.aclose()
    print(json.dumps({k: summary[k] for k in ("run_id", "headline", "agent_cost_usd", "judge_cost_usd")},
                     ensure_ascii=False, indent=1))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--cases", default="data/cases_eval.jsonl")
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--only", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--no-judge", action="store_true")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
