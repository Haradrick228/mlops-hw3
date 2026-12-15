# NimbusDesk support agent — MLOps HW3

Support agent for the fictional NimbusDesk service: versioned RAG with access scopes, five tools
behind a separate HTTP service, PostgreSQL + Qdrant, long-term user memory, an SSE stream, retries,
idempotency and budgets, OpenTelemetry tracing in Jaeger, an evaluation harness with an LLM judge,
a load generator, a release gate, and a baseline vs candidate comparison.

- Assignment: [ASSIGNMENT.md](ASSIGNMENT.md). Mapping of each requirement to code and checks: [PLAN.md](PLAN.md), [CHECKLIST.md](CHECKLIST.md).
- Report: [reports/REPORT.md](reports/REPORT.md). Live demo script: [reports/DEMO.md](reports/DEMO.md).

## Architecture

| Service (compose project `mlopshw3`) | Image (pinned) | Purpose | Host port |
|---|---|---|---|
| `app` | `mlopshw3/nimbus:1.0.0` (built, `python:3.12.12-slim-bookworm`) | agent API, SSE, orchestration | 127.0.0.1:28080 |
| `domain` | same image | NimbusDesk HTTP API over `service_state.json`: accounts, statuses, tickets, idempotent create | 127.0.0.1:28081 |
| `postgres` | `postgres:17.6-alpine` | DB `nimbus_app` (dialogs, messages, requests, audit, proposals, memory source of truth, KB registry); DB `nimbus_domain` (domain state) | 127.0.0.1:28432 |
| `qdrant` | `qdrant/qdrant:v1.17.0` | vectors only: `kb_chunks` (documents), `user_memory` (memory index) | 127.0.0.1:28633 |
| `jaeger` | `jaegertracing/all-in-one:1.76.0` (Badger storage on a volume) | trace viewer (OTLP/HTTP) | 127.0.0.1:28686 |

All containers, volumes, the network and the built image carry the label `aos=1` and the compose project `mlopshw3`.
The network uses an explicit subnet `10.231.77.0/24`. You can override it with `MLOPSHW3_SUBNET`.

Code layout: `src/nimbus/agent` (API, orchestrator, RAG, memory, tools, proposals, LLM providers),
`src/nimbus/domain` (domain service), `src/nimbus/eval` (scenario runner, judge, scoring, load, gate),
`configs/` (versioned agent configs, prompts, judge, release criteria), `tests/` (offline checks).

### Model

DeepSeek `deepseek-flash` (DeepSeek-V4.1-Flash) through the OpenAI-compatible API. The agent needs these capabilities:

- streaming (SSE);
- native function calling;
- a context of at least 8k tokens. The agent caps input at 6000 estimated tokens and output at 600 tokens per call.

No local model is needed, so there is no GPU profile.

The key is read only from the `DEEPSEEK_API_KEY` environment variable and never stored in the repository.
Without it, every offline part works (`make up/seed/health/test`), and `make health` reports the LLM as `unconfigured`.

## Run from a clean clone

Requirements: Docker with compose v2, GNU make, and [uv](https://docs.astral.sh/uv/). uv is used for eval/load on the host and fetches Python 3.12 itself.

```bash
git clone <this repo> mlops-hw3 && cd mlops-hw3
make up                 # creates .env with random test tokens, builds, starts, waits for health
make seed               # loads domain fixtures + knowledge index (run twice: no duplicates)
make health             # app + postgres + qdrant + domain + jaeger; LLM status shown separately
make test               # offline automated checks (fake LLM, hashing embedder, separate test DBs)
export DEEPSEEK_API_KEY=...            # grader's key, only for the real-LLM steps below
make eval CONFIG=baseline              # 2 attempts per scenario -> artifacts/eval/<run>/
make eval CONFIG=candidate
make load CONFIG=candidate CONCURRENCY=4   # or: make load-all (1, 4, 8)
make release-check                     # offline invariants + criteria on the saved results
make rollback-demo                     # baseline -> candidate -> baseline, dialogs preserved
python -m nimbus.cli chat --user alice # minimal CLI client (run via `uv run`)
make down                              # stop, keep data
```

| Command | Behaviour |
|---|---|
| `make up` | Builds and starts. Named volumes `mlopshw3_pgdata`, `mlopshw3_qdrant` and `mlopshw3_jaeger` keep data across `down`/`up`. |
| `make health` | Checks the required dependencies (non-zero exit if any is down). LLM availability is reported on a separate line. |
| `make seed` | Idempotent. Reference data is upserted, and seed tickets are inserted only if missing. Tickets created later are never touched. KB chunks have deterministic ids, so re-indexing the same version adds nothing. |
| `make test` | Runs `pytest` in a one-off container against the test databases `nimbus_test_*` and Qdrant collections `test_*`. No network calls to the LLM. |
| `make eval CONFIG=…` | Switches the running app to the config, then runs `data/cases_eval.jsonl` and `data/cases_custom.jsonl`. Each attempt runs in an isolated namespace. |
| `make load CONFIG=… CONCURRENCY=N` | Runs 3 warm-up requests (marked as such), then 30 measured requests of a fixed mix. Saves raw rows and a summary. |
| `make down` | Stops the services and keeps the data. |
| `make clean` | Runs `docker compose down -v --remove-orphans`, then removes the remaining `mlopshw3` volumes and the tagged image `mlopshw3/nimbus:1.0.0`. **It deletes this project's data only:** the containers, the three `mlopshw3_*` volumes (dialogs, memory, tickets, vectors, traces), the network and the `mlopshw3/nimbus` image. Other projects are not touched. Afterwards `make up && make seed` starts from the initial state. |

### Tokens and identities

`make env` (called by `make up`) writes `.env` with random opaque tokens for the fixture users alice, anton, olga and boris (`NIMBUS_TOKENS=user:token,...`). The file is git-ignored.

The domain service resolves the token to (user, tenant, role). The agent never takes identity from the model or from message text.

### Switching config / rollback

`make switch CONFIG=candidate` writes `APP_CONFIG` into `.env` and recreates only the `app` container. Data stays in the volumes.

Every request row stores `config_name`, `config_version` (a hash of config + prompt), `prompt_version`, `model` and `index_version`.

## Reused code (attribution)

Adapted from the author's own thesis repository `vkr-agentic-rag-ru` (MIT):

- reciprocal rank fusion (`vkr_rag/retrieval/rank.py`) → `nimbus/agent/rag.py::rrf`;
- Wilson interval and exact McNemar (`vkr_rag/eval/stats.py`) → `nimbus/eval/stats.py`;
- the YAML-config-plus-env layering pattern (`vkr_rag/config.py`) → `nimbus/common/config.py`.

Nothing else from that project is included.

## Educational-stand switches

`ALLOW_NAMESPACES=true` lets eval and tests isolate each scenario in its own namespace through the `X-Namespace` header.

`ALLOW_FAULTS=true` enables controlled faults, but only in non-default namespaces:

- domain `/_faults`: lost write response, 5xx, unavailability;
- app `X-Fault`: `vector_store_down`, `skip_vector_delete`.

Both switches must be off in any real deployment.
