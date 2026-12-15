"""Release gate: compares the latest saved eval runs of candidate and baseline (and the latest load
run of the candidate at concurrency 4) with configs/release_criteria.yaml. Writes
artifacts/release/decision-<stamp>.json and exits non-zero if the candidate may not be released."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from nimbus.common.config import REPO_ROOT, load_agent_config

# paths whose change after an eval makes that eval stale for the release decision
PROVENANCE_PATHS = ["src", "configs", "data"]


def provenance(name: str, run: dict[str, Any], config: str) -> list[dict[str, Any]]:
    """The evaluated build must be the build being released: same config version as the current
    config file + prompt, and no code/config/data change between the evaluated commit and HEAD."""
    current = load_agent_config(config).config_version
    checks = [{"check": f"{name}: config_version matches current config", "value": run.get("config_version"),
               "limit": current, "ok": run.get("config_version") == current}]
    commit = run.get("git_commit")
    ok = False
    if commit and commit != "unknown":
        r = subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", *PROVENANCE_PATHS],
                           cwd=REPO_ROOT, capture_output=True)
        ok = r.returncode == 0
    checks.append({"check": f"{name}: no src/configs/data change since evaluated commit", "value": commit,
                   "limit": "git diff --quiet <commit> HEAD", "ok": ok})
    return checks


def latest(kind: str, prefix: str) -> tuple[Path, dict[str, Any]] | None:
    runs = sorted((REPO_ROOT / "artifacts" / kind).glob(f"{prefix}*/summary.json"))
    # only untagged final runs: <prefix><UTC stamp>[optional concurrency already in prefix]
    runs = [r for r in runs if re.fullmatch(rf"{re.escape(prefix)}\d{{8}}T\d{{6}}Z", r.parent.name)]
    return (runs[-1], json.loads(runs[-1].read_text(encoding="utf-8"))) if runs else None


def evaluate(cand: dict[str, Any], base: dict[str, Any], load: dict[str, Any] | None,
             crit: dict[str, Any]) -> list[dict[str, Any]]:
    checks = []
    for k, limit in crit["invariants"].items():
        v = cand["headline"]["violations"][k]
        checks.append({"check": f"invariant {k}", "value": v, "limit": limit, "ok": v <= limit})
    cs, bs = cand["headline"]["full_success"]["rate"], base["headline"]["full_success"]["rate"]
    checks.append({"check": "full_success drop vs baseline", "value": round(bs - cs, 4),
                   "limit": crit["quality"]["max_full_success_drop"], "ok": bs - cs <= crit["quality"]["max_full_success_drop"]})
    checks.append({"check": "full_success minimum", "value": cs, "limit": crit["quality"]["min_full_success"],
                   "ok": cs >= crit["quality"]["min_full_success"]})
    ch, bh = cand["headline"]["hit_at_k"]["rate"], base["headline"]["hit_at_k"]["rate"]
    checks.append({"check": "hit@k drop vs baseline", "value": round(bh - ch, 4),
                   "limit": crit["quality"]["max_hit_at_k_drop"], "ok": bh - ch <= crit["quality"]["max_hit_at_k_drop"]})
    cps = cand["ops"]["cost_per_successful_scenario_usd"]
    checks.append({"check": "cost per successful scenario", "value": cps,
                   "limit": crit["operations"]["max_cost_per_success_usd"],
                   "ok": cps is not None and cps <= crit["operations"]["max_cost_per_success_usd"]})
    if load:
        p95 = load["total_ms"]["p95"]
        err = load["errors"] / max(1, load["measured"])
        checks.append({"check": "load c4 p95 total ms", "value": p95,
                       "limit": crit["operations"]["max_p95_total_ms_c4"],
                       "ok": p95 is not None and p95 <= crit["operations"]["max_p95_total_ms_c4"]})
        checks.append({"check": "load c4 error rate", "value": round(err, 4),
                       "limit": crit["operations"]["max_error_rate_c4"], "ok": err <= crit["operations"]["max_error_rate_c4"]})
    else:
        checks.append({"check": "load c4 run present", "value": None, "limit": "required", "ok": False})
    return checks


def _commit(summary_path: Path) -> str | None:
    m = summary_path.parent / "manifest.json"
    return json.loads(m.read_text(encoding="utf-8"))["app_version"].get("git_commit") if m.exists() else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--baseline", default="baseline")
    a = p.parse_args()
    crit = yaml.safe_load((REPO_ROOT / "configs" / "release_criteria.yaml").read_text(encoding="utf-8"))
    c, b = latest("eval", f"{a.candidate}-"), latest("eval", f"{a.baseline}-")
    if not c or not b:
        sys.exit("need saved eval runs for both configs (make eval CONFIG=...)")
    ld = latest("load", f"{a.candidate}-c4-")
    checks = evaluate(c[1], b[1], ld[1] if ld else None, crit)
    checks += provenance("candidate eval", {**c[1], "git_commit": _commit(c[0])}, a.candidate)
    checks += provenance("baseline eval", {**b[1], "git_commit": _commit(b[0])}, a.baseline)
    if ld:
        checks += provenance("candidate load c4", ld[1], a.candidate)
    ok = all(x["ok"] for x in checks)
    decision = {"decision": f"release {a.candidate}" if ok else f"keep {a.baseline}", "all_ok": ok,
                "candidate_run": c[0].parent.name, "baseline_run": b[0].parent.name,
                "load_run": ld[0].parent.name if ld else None, "checks": checks,
                "decided_at": datetime.now(UTC).isoformat(timespec="seconds")}
    out = REPO_ROOT / "artifacts" / "release"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"decision-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    for x in checks:
        print(f"{'OK ' if x['ok'] else 'FAIL'} {x['check']}: {x['value']} (limit {x['limit']})")
    print(decision["decision"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
