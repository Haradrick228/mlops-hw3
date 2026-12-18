# Checklist: ASSIGNMENT.md → code → evidence

| § | Requirement | Code | Evidence |
|---|---|---|---|
| 1 | App, PostgreSQL, vector store, domain HTTP service, trace viewer | `docker-compose.yml`, `Dockerfile` | `make up`, `make health` |
| 1 | Pinned dependencies and images; versioned config (model, retrieval, prompts, timeouts, budgets) | `pyproject.toml`+`uv.lock`, image tags, `configs/*.yaml`, `configs/prompts/` | `git log configs/` |
| 1 | make up/health/seed/test/eval/load/down/clean | `Makefile` | README table; `make seed` twice gives 0 new rows |
| 1 | Restart keeps dialogs | PG volume; `requests` recovery in `agent/store.py::migrate` | `test_restart_keeps_dialogs_and_memory`; eval memory cases with a real `docker compose restart app` |
| 1 | Client (CLI) | `src/nimbus/cli.py chat` | `reports/DEMO.md` |
| 2 | Chunking, embeddings, search; `document_id/version/chunk_id/scope`, link to source offsets | `agent/rag.py` (`kb_documents`, `kb_chunks`, Qdrant payload) | `test_chunker_keeps_offsets` |
| 2 | Idempotent reindex; old versions leave normal search | `KnowledgeBase.ingest` (deterministic ids, `active` flag) | `test_kb_reindex_idempotent_and_document_update` |
| 2 | Only current + accessible documents, filtered before the LLM | `_qdrant_filter`, `_lexical_candidates`, `is_allowed` | `test_rag_access_scope`; eval `access_or_freshness_errors = 0` |
| 2 | Source ids in the answer | prompt `sys-v1`, `CITE_RE` → `sources` event | eval `cited`, judge `support` |
| 2 | Insufficient evidence policy; conflicting versions | prompt; obsolete excluded | eval-23, own-11, own-10, eval-01 (no 512) |
| 2 | Trace: hits, scores, filters, index version, context composition; context budget order | `orchestrator.py` `rag.search` attributes, `retrievals` table, `context.py` | `artifacts/traces/*`; `test_context_budget_drop_order` |
| 3 | 5 tools with argument and result schemas; validation; controlled errors; no SQL/URL/shell | `agent/tools.py` | `test_tool_validation_errors`, `test_tool_schemas_forbid_identity_override` |
| 3 | Identity from trusted code; user/operator roles; other tenant denied | `domain/app.py` tokens, `agent/app.py::caller` | `test_cross_tenant_ticket_denied_and_not_in_context`; eval-19/20, own-01/02 |
| 3 | Proposal + separate confirmation bound to user/content/id; edit needs new confirmation | `agent/proposals.py` | `test_proposal_confirmation_and_idempotency`, `test_edited_proposal_requires_new_confirmation`; eval-15..18 |
| 3 | Step and repeat limits | `orchestrator.py` budgets | `test_agent_loop_limit` |
| 3 | Several tools vs no extra tool | — | eval tools 14/14; unneeded-tool metric; trace 2 |
| 4 | Dialogs, messages, request states in PG | `agent/store.py` | `GET /v1/dialogs/{id}/messages`, `requests` |
| 4 | Memory save/get/update/delete; owner, id, version, tombstone; semantic search | `agent/memory.py`, `/v1/memory` | `test_memory_lifecycle_stale_vector_and_isolation`; eval memory 12/12 |
| 4 | Stale vector cannot resurrect; rebuild from PG | `MemoryService.retrieve` recheck, `rebuild_index`, `cli reindex-memory` | eval-13/dev-13 (`stale_vector_memory`) |
| 4 | Same-dialog concurrency policy (409); partial answer never becomes history | partial unique index; commit only on completion | `test_same_dialog_conflict_other_dialogs_parallel`, `test_cancel_marks_request_and_keeps_history_clean` |
| 5 | SSE with service events separate from text; request id and states | `agent/app.py` | `test_sse_flow_tool_and_trace` |
| 5 | Disconnect → loop stops | `stream()` finally → task.cancel | `make faults-demo` → `disconnect` |
| 5 | 429 / 5xx / timeout / bad tool call / vector store down / HTTP tool error / lost write / client abort | `llm.py`, `domain_client.py`, `rag.py`, `domain/app.py` faults | `test_llm_*`, `test_broken_stream_is_not_glued`, `test_deadline_limits_request`, `test_vector_store_down`, `test_lost_write_*`, `make faults-demo` |
| 5 | idempotency_key scope, mismatch → 409, no glued partial generations | `proposals.py`, `app.py`, `reset` event | `test_chat_idempotency_key`, `test_proposal_confirmation_and_idempotency` |
| 5 | Budgets: LLM calls, input, output, tools, duration, concurrency; cost estimate; pre / between / post | `configs/*.yaml budget`, `orchestrator.py`, `context.py` | REPORT §2 table |
| 6 | OTel → Jaeger; one trace per request across all stages | `common/tracing.py`, spans in `orchestrator.py` | `artifacts/traces/*.json` |
| 6 | LLM call attributes, redacted context snapshot | `call_llm` | trace JSON, `llm_calls` table |
| 6 | TTFT user / per LLM call, durations, error/cancel/retry/limit rates, tokens, cost | `requests`, `llm_calls`, `eval/scoring.py`, `eval/load.py` | eval `summary.json` `ops`, load summaries |
| 6 | Four traces analysed | — | REPORT §7 |
| 7 | Baseline and candidate with one change; hypothesis and criteria before final run | `configs/`, `reports/EXPERIMENT.md`, `configs/release_criteria.yaml` | `reports/EXPERIMENT.md`, fixed 2026-12-15 before the final runs (history squashed for publication) |
| 7 | ≥12 own scenarios (access ×2, memory ×2, retry ×2, injection ×2) | `data/cases_custom.jsonl` (18, field `detects`) | `test_data_fixtures_valid` |
| 7 | Retrieval, answer, tools, memory, full scenario, operations | `eval/run.py`, `eval/scoring.py` | REPORT §5–6 |
| 7 | LLM judge fixed, 12+ manual checks | `configs/judge.yaml`, `prompts/judge_v1.md` | `artifacts/eval/manual_review.jsonl` (14) |
| 7 | ≥2 attempts per config, run-to-run differences | `--attempts 2` | `by_attempt`, `run_to_run_flips` |
| 7 | Load 1/4/8 × 30 after warm-up; p50/p95, success, throughput | `eval/load.py` | `artifacts/load/*` |
| 8 | Versions in every result | `requests.config_version/index_version`, eval `manifest.json` | — |
| 8 | Pre-release automated check (functional + compact scenarios), real-LLM stage separate | `make release-check` (`-m release` + `eval/gate.py`) | `artifacts/release/decision-*.json` |
| 8 | Switch and rollback without losing dialogs | `make switch`, `scripts/rollback_demo.py` | `artifacts/release/rollback-*.json` |
| 8 | Release decision | — | REPORT §8 |
