"""Export Jaeger traces for selected requests to artifacts/traces/<name>.json.
Usage: python scripts/export_traces.py [name=trace_id ...]; without arguments exports the traces
listed in artifacts/traces/selected.json ({"name": "trace_id"})."""

import json
import sys

import httpx

from nimbus.common.config import REPO_ROOT

JAEGER = "http://localhost:28686"
out = REPO_ROOT / "artifacts" / "traces"
out.mkdir(parents=True, exist_ok=True)
pairs = dict(a.split("=", 1) for a in sys.argv[1:]) or json.loads((out / "selected.json").read_text(encoding="utf-8"))
for name, tid in pairs.items():
    r = httpx.get(f"{JAEGER}/api/traces/{tid}", timeout=20)
    r.raise_for_status()
    data = r.json()["data"][0]
    spans = sorted(data["spans"], key=lambda s: s["startTime"])
    t0 = spans[0]["startTime"]
    summary = [{"op": s["operationName"], "start_ms": round((s["startTime"] - t0) / 1000, 1),
                "dur_ms": round(s["duration"] / 1000, 1),
                "tags": {t["key"]: t["value"] for t in s["tags"] if t["key"].startswith(("nimbus.", "gen_ai.", "error",
                                                                                          "otel.status"))}}
               for s in spans]
    (out / f"{name}.json").write_text(json.dumps({"trace_id": tid, "spans": summary, "raw": data},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: {len(spans)} spans -> artifacts/traces/{name}.json")
