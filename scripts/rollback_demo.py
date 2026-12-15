"""Switch baseline -> candidate -> baseline on the running stack and show that dialogs survive and
each request records the config version that actually served it. Uses the real LLM (3 short requests).
Output: artifacts/release/rollback-<stamp>.json"""

import asyncio
import json
import subprocess
import time
from datetime import UTC, datetime

import httpx

from nimbus.client import AgentClient
from nimbus.common.config import REPO_ROOT
from nimbus.eval.run import APP_URL, load_tokens


def switch(name: str) -> None:
    subprocess.run(["uv", "run", "--frozen", "python", "scripts/set_config.py", name], cwd=REPO_ROOT, check=True)
    subprocess.run(["docker", "compose", "up", "-d", "--wait", "app"], cwd=REPO_ROOT, check=True,
                   capture_output=True)


async def version() -> dict:
    async with httpx.AsyncClient() as h:
        for _ in range(60):
            try:
                return (await h.get(f"{APP_URL}/v1/version")).json()
            except httpx.HTTPError:
                time.sleep(1)
    raise RuntimeError("app not reachable")


async def main() -> None:
    tokens = load_tokens()
    log = []
    switch("baseline")
    c = AgentClient(APP_URL, tokens["alice"])
    d = await c.new_dialog()
    for cfg, q in [("baseline", "Сколько дней хранится корзина на Team?"),
                   ("candidate", "А сколько версий файла хранится на Team?"),
                   ("baseline", "А какой максимальный размер файла на Team?")]:
        if (await version())["config_name"] != cfg:
            await c.aclose()
            switch(cfg)
            c = AgentClient(APP_URL, tokens["alice"])
        v = await version()
        r = await c.send(d, q)
        log.append({"config": v["config_name"], "config_version": v["config_version"], "request_id": r.request_id,
                    "status": r.status})
    msgs = (await c.get(f"/v1/dialogs/{d}/messages")).json()["messages"]
    await c.aclose()
    result = {"dialog_id": d, "steps": log, "messages_after_rollback": len(msgs),
              "config_versions_in_history": [m["config_version"] for m in msgs if m["role"] == "assistant"],
              "ok": len(msgs) == 6 and [x["config"] for x in log] == ["baseline", "candidate", "baseline"]}
    out = REPO_ROOT / "artifacts" / "release" / f"rollback-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=1))


asyncio.run(main())
