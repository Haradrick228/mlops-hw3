# PLAN — ASSIGNMENT.md point → module → check

Stack (compose project `mlopshw3`, label `aos=1`): `app` (FastAPI agent, SSE), `domain` (FastAPI NimbusDesk HTTP API), `postgres` (pgvector image used as plain PG: DBs `nimbus_app`, `nimbus_domain`), `qdrant` (vectors: `kb_chunks`, `user_memory`), `jaeger` (OTLP traces, badger storage on a volume).
LLM: DeepSeek (`deepseek-flash`, OpenAI-compatible, streaming + function calling). Fake provider for tests/fault simulation.

| # | Requirement | Module | Check / evidence |
|---|---|---|---|
| 1 | make up/health/seed/test/eval/load/down/clean, pinned deps/images, versioned config | `Makefile`, `docker-compose.yml`, `uv.lock`, `configs/*.yaml` | `make up && make seed && make seed && make health`; reviewer clean clone |
| 1 | restart keeps dialogs | PG volume | `tests/integration` + `scripts/rollback_demo.py` |
| 2 | chunking, embeddings, doc_id/version/chunk_id/scope, idempotent reindex, obsolete excluded | `nimbus/agent/rag.py` | `tests/test_rag.py`, `make demo-docupdate` |
| 2 | access filter before LLM, citations doc@version, insufficient evidence policy | `rag.py`, `orchestrator.py`, prompts | eval categories rag/unknown/conflict/access |
| 2 | trace: hits, scores, filters, index version, context composition; context budget order | `context.py`, `tracing.py` | Jaeger export `artifacts/traces/*.json` |
| 3 | 5 tools, typed schemas, validation, controlled errors, no free SQL/URL/shell | `nimbus/agent/tools.py` | `tests/test_tools.py` |
| 3 | trusted identity (opaque tokens), roles user/operator, cross-tenant denied | `domain_api/app.py`, `agent/auth.py` | tests + eval access cases |
| 3 | proposal → explicit confirm bound to user+content+id; edit → new confirm | `agent/proposals.py` | tests + eval actions cases |
| 3 | step limit, repeated-call limit | `agent/budget.py` | tests (fake LLM loops) |
| 4 | dialogs/messages/requests in PG; memory CRUD, versions, tombstones; vector recheck against PG; reindex from PG | `agent/memory.py`, `agent/db.py` | tests + eval memory cases (stale vector fault) |
| 4 | same-dialog concurrency → 409 conflict; partial answers never become history | `agent/app.py`, `db.py` | tests |
| 5 | SSE: service events vs text deltas; request states; disconnect → cancel | `agent/app.py`, `orchestrator.py` | tests |
| 5 | 429/5xx/timeout retries with deadline; tool HTTP errors; vector store down; lost write; idempotency key scope & conflicts | `llm.py`, `domain_client.py`, `domain_api` | `tests/test_faults.py` (fake, no paid calls) |
| 5 | budgets: LLM calls, input tokens, max output, tool calls, deadline, concurrency; cost estimate | `budget.py`, `pricing.py` | tests + report table pre/between/post |
| 6 | OTel → Jaeger; spans for history/memory/rag/llm/tool/stream/commit; LLM attrs; redacted context snapshot | `tracing.py` | `make traces` export; report §7 |
| 6 | TTFT user, TTFT per LLM call, durations, error/cancel/retry/limit rates, tokens, cost | `requests` table, `eval/metrics.py` | `artifacts/eval/*/summary.json`, load results |
| 7 | baseline vs candidate (one change: dense → hybrid BM25+dense RRF), ≥2 runs, 12+ own cases, judge + 12 manual checks, load 1/4/8×30 | `nimbus/eval/*`, `data/cases_custom.jsonl` | `artifacts/eval`, `artifacts/load`, `reports/REPORT.md` |
| 8 | versions in every result; release gate; switch + rollback without losing dialogs | `eval/gate.py`, `scripts/rollback_demo.py` | `make release-check`, `artifacts/release/*` |
