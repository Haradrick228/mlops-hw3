"""LLM judge for semantic checks (required facts, source support, textual forbidden/expected effects).
Model/prompt/scale are fixed in configs/judge.yaml + configs/prompts/judge_v1.md; judge cost is
accounted separately from agent cost."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from nimbus.common.config import REPO_ROOT


@dataclass
class JudgeConfig:
    model: str
    base_url: str
    temperature: float
    max_tokens: int
    thinking: str
    prompt_version: str
    prompt: str
    price_in_miss: float
    price_in_hit: float
    price_out: float

    @classmethod
    def load(cls, path: Path = REPO_ROOT / "configs" / "judge.yaml") -> JudgeConfig:
        d = yaml.safe_load(path.read_text(encoding="utf-8"))
        d["prompt"] = (path.parent / d.pop("prompt_file")).read_text(encoding="utf-8")
        return cls(**d)


class Judge:
    def __init__(self, cfg: JudgeConfig, api_key: str) -> None:
        self.cfg = cfg
        self.http = httpx.AsyncClient(base_url=cfg.base_url, timeout=90,
                                      headers={"Authorization": f"Bearer {api_key}"})
        self.cost_usd = 0.0
        self.calls = 0

    async def aclose(self) -> None:
        await self.http.aclose()

    async def grade(self, item: dict[str, Any]) -> dict[str, Any]:
        body = {"model": self.cfg.model, "temperature": self.cfg.temperature, "max_tokens": self.cfg.max_tokens,
                "thinking": {"type": self.cfg.thinking},
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": self.cfg.prompt},
                             {"role": "user", "content": json.dumps(item, ensure_ascii=False)}]}
        last_err = None
        for _ in range(2):  # one retry
            try:
                r = await self.http.post("/chat/completions", json=body)
                r.raise_for_status()
                d = r.json()
                u = d.get("usage", {})
                hit = u.get("prompt_cache_hit_tokens", 0)
                miss = u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0) - hit)
                self.cost_usd += (hit * self.cfg.price_in_hit + miss * self.cfg.price_in_miss
                                  + u.get("completion_tokens", 0) * self.cfg.price_out) / 1e6
                self.calls += 1
                out = json.loads(d["choices"][0]["message"]["content"])
                out["_usage"] = u
                return out
            except (httpx.HTTPError, json.JSONDecodeError, KeyError) as e:
                last_err = e
        return {"error": f"judge_failed: {type(last_err).__name__}"}
