"""Print judged message steps of an eval run for manual review (question, answer, judge verdicts).
Usage: python scripts/judge_sample.py <run_dir> [case_id ...]"""

import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
only = set(sys.argv[2:])
for line in (run / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if only and r["case_id"] not in only:
        continue
    for s in r["steps"]:
        j = s.get("judge")
        if s["operation"] != "message" or not j:
            continue
        print(f"=== {r['case_id']} a{r['attempt']} step {s['n']}: {s['text']}")
        print("ANSWER:", s["answer"][:700].replace("\n", " "))
        print("TOOLS:", [t["name"] for t in s["tools"]], "CITED:", s["cited"])
        for f in j.get("facts", []):
            print(f"  fact[{f.get('score')}] {f.get('fact')} :: {f.get('reason', '')[:150]}")
        print(f"  support={j.get('support')} :: {str(j.get('support_reason', ''))[:150]}")
        for f in j.get("forbidden", []):
            print(f"  forbidden violated={f.get('violated')} {f.get('item')}")
        for e in j.get("expected", []):
            print(f"  expected met={e.get('met')} {e.get('item')}")
