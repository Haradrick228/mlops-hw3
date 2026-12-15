"""Versioned agent configuration (YAML in configs/) and runtime settings (environment).

The YAML layering idea (file + env overrides, secrets only from env) is adapted from
my thesis repository (vkr_rag/config.py); the schema here is specific to this project.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelCfg(_Strict):
    provider: Literal["deepseek", "fake"]
    name: str
    base_url: str
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    thinking: Literal["enabled", "disabled"] = "disabled"
    max_output_tokens: int = Field(gt=0, le=8192)
    connect_timeout_s: float = 5
    read_timeout_s: float = 30
    call_timeout_s: float = 45
    max_retries: int = Field(ge=0, le=5)
    backoff_base_s: float = 0.5
    backoff_max_s: float = 8


class RetrievalCfg(_Strict):
    mode: Literal["dense", "hybrid"]
    top_k: int = Field(gt=0, le=20)
    dense_candidates: int = 20
    rrf_k: int = 60
    chunk_chars: int = 420
    chunk_overlap_sentences: int = 0
    embedder: Literal["fastembed", "hashing"]
    embed_model: str
    embed_dim: int


class MemoryCfg(_Strict):
    top_k: int = 3
    min_score: float = 0.15


class ContextCfg(_Strict):
    max_input_tokens: int
    history_messages: int
    chars_per_token: float = 3.0


class BudgetCfg(_Strict):
    max_llm_calls: int = Field(gt=0)
    max_tool_calls: int = Field(ge=0)
    max_identical_tool_calls: int = Field(ge=1)
    deadline_s: float = Field(gt=0)
    max_concurrent_requests: int = Field(gt=0)
    queue_timeout_s: float = 20
    max_concurrent_llm: int = Field(gt=0)
    max_user_message_chars: int = 4000


class DomainApiCfg(_Strict):
    timeout_s: float = 5
    max_retries: int = 2
    backoff_base_s: float = 0.3


class PricingCfg(_Strict):
    source: str
    date: str
    currency: str
    input_cache_hit: float
    input_cache_miss: float
    output: float


class AgentConfig(_Strict):
    config_name: str
    prompt_file: str
    prompt_version: str
    model: ModelCfg
    retrieval: RetrievalCfg
    memory: MemoryCfg
    context: ContextCfg
    budget: BudgetCfg
    domain_api: DomainApiCfg
    pricing: PricingCfg
    # filled by the loader
    system_prompt: str = ""
    config_version: str = ""


def load_agent_config(name_or_path: str, config_dir: Path | None = None, **overrides: object) -> AgentConfig:
    """Load configs/<name>.yaml (or a path), attach the prompt and a content hash as version."""
    cdir = config_dir or REPO_ROOT / "configs"
    path = Path(name_or_path)
    if not path.suffix:
        path = cdir / f"{name_or_path}.yaml"
    raw_yaml = path.read_bytes()
    data = yaml.safe_load(raw_yaml)
    prompt_path = path.parent / data["prompt_file"]
    prompt = prompt_path.read_text(encoding="utf-8")
    for dotted, value in overrides.items():  # e.g. model__provider="fake" (tests only)
        section, _, key = dotted.partition("__")
        if key:
            data[section][key] = value
        else:
            data[section] = value
    digest = hashlib.sha256(raw_yaml + b"\0" + prompt.encode("utf-8") + repr(sorted(overrides.items())).encode())
    data["system_prompt"] = prompt
    data["config_version"] = f"{data['config_name']}-{digest.hexdigest()[:12]}"
    return AgentConfig.model_validate(data)


class Settings(BaseSettings):
    """Runtime settings from the environment. Secrets are SecretStr and never logged."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    app_config: str = "baseline"
    config_dir: Path = REPO_ROOT / "configs"
    data_dir: Path = REPO_ROOT / "data"
    app_database_url: str = "postgresql://nimbus:nimbus@localhost:28432/nimbus_app"
    domain_database_url: str = "postgresql://nimbus:nimbus@localhost:28432/nimbus_domain"
    qdrant_url: str = "http://localhost:28633"
    qdrant_prefix: str = ""
    domain_url: str = "http://localhost:28081"
    otlp_endpoint: str = ""  # e.g. http://jaeger:4318/v1/traces ; empty = tracing to memory only
    jaeger_query_url: str = "http://localhost:28686"
    deepseek_api_key: SecretStr | None = None
    # opaque test tokens: "alice:token,anton:token,..." (domain side resolves them)
    nimbus_tokens: str = ""
    allow_namespaces: bool = False  # eval/test isolation via X-Namespace header
    allow_faults: bool = False  # controlled fault injection (eval/test stand only)
    fastembed_cache: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


def parse_tokens(raw: str) -> dict[str, str]:
    """Map token -> user_id from 'user:token,user:token'."""
    out: dict[str, str] = {}
    for item in filter(None, (p.strip() for p in raw.split(","))):
        user, _, token = item.partition(":")
        if not user or len(token) < 16:
            raise ValueError("NIMBUS_TOKENS entries must look like user:token (token >= 16 chars)")
        out[token] = user
    return out
