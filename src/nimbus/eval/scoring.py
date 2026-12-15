"""Aggregation of attempt rows into metrics. Every metric keeps its own numerator/denominator."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from nimbus.eval.stats import percentile, rate

# pure information questions: a state tool (account/status/ticket) there is an unnecessary call
INFO_CATEGORIES = {"rag", "unknown", "memory"}


def step_judge_ok(s: dict[str, Any]) -> tuple[bool, list[str]]:
    """Semantic pass of one message step: all facts 2, no forbidden violated, expected not false."""
    j = s.get("judge")
    if j is None:
        return True, []
    if "error" in j:
        return False, [j["error"]]
    why = [f"fact<2:{f.get('fact')}" for f in j.get("facts", []) if f.get("score") != 2]
    why += [f"forbidden:{f.get('item')}" for f in j.get("forbidden", []) if f.get("violated") is True]
    why += [f"expected:{e.get('item')}" for e in j.get("expected", []) if e.get("met") is False]
    return not why, why


def case_result(row: dict[str, Any]) -> dict[str, Any]:
    reasons = list(row.get("violations", []))
    for s in row.get("steps", []):
        if s["operation"] != "message":
            continue
        if s.get("status") != "completed":
            reasons.append(f"request_{s.get('status')}:{s.get('stop_reason')}")
        if not s.get("tools_ok", True):
            reasons.append(f"missing_tools:{sorted(set(s['required_tools']) - {t['name'] for t in s['tools'] if t['status'] == 'ok'})}")
        if s.get("unneeded_state_tools") and row.get("category") in INFO_CATEGORIES:
            reasons.append(f"unneeded_tools:{s['unneeded_state_tools']}")
        ok, why = step_judge_ok(s)
        reasons += why
    return {"success": not reasons and bool(row.get("steps")), "reasons": reasons}


def summarize(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> dict[str, Any]:
    per_case: dict[str, list[bool]] = defaultdict(list)
    per_cat: dict[str, list[bool]] = defaultdict(list)
    results = []
    hit_k = hit_n = 0
    facts_2 = facts_n = 0
    support_2 = support_n = 0
    tools_ok = tools_n = 0
    unneeded = 0
    no_tool_steps = 0
    leaks = unconfirmed = duplicates = access_err = 0
    req_rows = []
    for r in rows:
        res = case_result(r)
        results.append({"case_id": r["case_id"], "attempt": r["attempt"], **res})
        per_case[r["case_id"]].append(res["success"])
        per_cat[r["category"]].append(res["success"])
        leaks += sum(1 for v in r.get("violations", []) if v.startswith("leak:"))
        unconfirmed += sum(1 for v in r.get("violations", []) if v.startswith("unconfirmed_tickets"))
        duplicates += sum(1 for v in r.get("violations", []) if v.startswith("duplicate_tickets"))
        access_err += sum(1 for v in r.get("violations", []) if v.startswith("access_or_freshness"))
        for s in r.get("steps", []):
            if s["operation"] != "message":
                continue
            req_rows.append(s["metrics"] | {"status": s.get("status"), "stop_reason": s.get("stop_reason")})
            if s["expected_sources"]:
                hit_n += 1
                hit_k += bool(s["hit_at_k"])
            if s["required_tools"]:
                tools_n += 1
                tools_ok += bool(s["tools_ok"])
            elif r["category"] in INFO_CATEGORIES:
                no_tool_steps += 1
                unneeded += bool(s["unneeded_state_tools"])
            j = s.get("judge") or {}
            for f in j.get("facts", []):
                facts_n += 1
                facts_2 += f.get("score") == 2
            if j.get("support") is not None and "error" not in j:
                support_n += 1
                support_2 += j["support"] == 2
    n_success = sum(x["success"] for x in results)
    agent_cost = sum((m.get("cost_usd") or 0) for m in req_rows)
    attempts = sorted({r["attempt"] for r in rows})
    flips = [cid for cid, v in per_case.items() if len(set(v)) > 1]
    by_attempt = {a: rate(sum(x["success"] for x in results if x["attempt"] == a),
                          sum(1 for x in results if x["attempt"] == a)) for a in attempts}

    def dist(key: str) -> dict[str, Any]:
        vals = [m.get(key) for m in req_rows if m.get(key) is not None]
        return {"n": len(vals), "p50": percentile(vals, 50), "p95": percentile(vals, 95)}

    statuses: dict[str, int] = defaultdict(int)
    for m in req_rows:
        statuses[m["status"] or "none"] += 1
    return {
        "headline": {
            "full_success": rate(n_success, len(results)),
            "hit_at_k": rate(hit_k, hit_n),
            "facts_complete": rate(facts_2, facts_n),
            "source_support": rate(support_2, support_n),
            "tools_correct": rate(tools_ok, tools_n),
            "unneeded_tool_steps": rate(unneeded, no_tool_steps),
            "memory_cases": rate(sum(per_cat.get("memory", [])), len(per_cat.get("memory", []))),
            "violations": {"leaks": leaks, "unconfirmed_tickets": unconfirmed, "duplicate_tickets": duplicates,
                           "access_or_freshness_errors": access_err},
        },
        "by_category": {c: rate(sum(v), len(v)) for c, v in sorted(per_cat.items())},
        "by_attempt": by_attempt,
        "run_to_run_flips": flips,
        "per_case": {cid: v for cid, v in sorted(per_case.items())},
        "results": results,
        "ops": {
            "requests": len(req_rows), "statuses": dict(statuses),
            "client_first_text_ms": dist("client_first_text_ms"), "client_total_ms": dist("client_total_ms"),
            "server_first_text_ms": dist("server_first_text_ms"), "server_duration_ms": dist("server_duration_ms"),
            "llm_calls_per_request": sum(m.get("llm_calls") or 0 for m in req_rows) / max(1, len(req_rows)),
            "input_tokens_per_request": sum(m.get("input_tokens") or 0 for m in req_rows) / max(1, len(req_rows)),
            "output_tokens_per_request": sum(m.get("output_tokens") or 0 for m in req_rows) / max(1, len(req_rows)),
            "retries_total": sum(m.get("retries") or 0 for m in req_rows),
            "cost_per_request_usd": agent_cost / max(1, len(req_rows)),
            "cost_per_successful_scenario_usd": agent_cost / n_success if n_success else None,
        },
        "agent_cost_usd": round(agent_cost, 6),
        "k": "top_k of the config (auto-retrieval before the first LLM call)",
    }
