# Чек-лист: ASSIGNMENT.md → код → подтверждение

| § | Требование | Код | Подтверждение |
|---|---|---|---|
| 1 | Приложение, PostgreSQL, векторное хранилище, доменный HTTP-сервис, просмотр трасс | `docker-compose.yml`, `Dockerfile` | `make up`, `make health` |
| 1 | Зафиксированные зависимости и образы; версионируемый конфиг (модель, поиск, промпты, таймауты, бюджеты) | `pyproject.toml`+`uv.lock`, теги образов, `configs/*.yaml`, `configs/prompts/` | `git log configs/` |
| 1 | make up/health/seed/test/eval/load/down/clean | `Makefile` | таблица в README; повторный `make seed` даёт 0 новых строк |
| 1 | Перезапуск сохраняет диалоги | том PG; восстановление `requests` в `agent/store.py::migrate` | `test_restart_keeps_dialogs_and_memory`; кейсы памяти в eval с реальным `docker compose restart app` |
| 1 | Клиент (CLI) | `src/nimbus/cli.py chat` | `reports/DEMO.md` |
| 2 | Чанкинг, эмбеддинги, поиск; `document_id/version/chunk_id/scope`, привязка к смещениям в источнике | `agent/rag.py` (`kb_documents`, `kb_chunks`, payload в Qdrant) | `test_chunker_keeps_offsets` |
| 2 | Идемпотентная переиндексация; старые версии выпадают из обычного поиска | `KnowledgeBase.ingest` (детерминированные id, флаг `active`) | `test_kb_reindex_idempotent_and_document_update` |
| 2 | Только актуальные и доступные документы, фильтрация до LLM | `_qdrant_filter`, `_lexical_candidates`, `is_allowed` | `test_rag_access_scope`; eval `access_or_freshness_errors = 0` |
| 2 | Идентификаторы источников в ответе | промпт `sys-v1`, `CITE_RE` → событие `sources` | eval `cited`, судья `support` |
| 2 | Политика при недостатке данных; конфликтующие версии | промпт; устаревшие исключаются | eval-23, own-11, own-10, eval-01 (без 512) |
| 2 | Трасса: попадания, оценки, фильтры, версия индекса, состав контекста; порядок урезания контекста по бюджету | атрибуты `rag.search` в `orchestrator.py`, таблица `retrievals`, `context.py` | `artifacts/traces/*`; `test_context_budget_drop_order` |
| 3 | 5 инструментов со схемами аргументов и результатов; валидация; управляемые ошибки; никаких SQL/URL/shell | `agent/tools.py` | `test_tool_validation_errors`, `test_tool_schemas_forbid_identity_override` |
| 3 | Идентичность из доверенного кода; роли user/operator; доступ к чужому тенанту запрещён | токены в `domain/app.py`, `agent/app.py::caller` | `test_cross_tenant_ticket_denied_and_not_in_context`; eval-19/20, own-01/02 |
| 3 | Предложение + отдельное подтверждение, привязанное к пользователю/содержимому/id; после правки нужно новое подтверждение | `agent/proposals.py` | `test_proposal_confirmation_and_idempotency`, `test_edited_proposal_requires_new_confirmation`; eval-15..18 |
| 3 | Лимиты шагов и повторов | бюджеты в `orchestrator.py` | `test_agent_loop_limit` |
| 3 | Несколько инструментов vs ни одного лишнего | — | eval tools 14/14; метрика лишних инструментов; трасса 2 |
| 4 | Диалоги, сообщения, состояния запросов в PG | `agent/store.py` | `GET /v1/dialogs/{id}/messages`, `requests` |
| 4 | Память: сохранение/чтение/обновление/удаление; владелец, id, версия, tombstone; семантический поиск | `agent/memory.py`, `/v1/memory` | `test_memory_lifecycle_stale_vector_and_isolation`; eval memory 12/12 |
| 4 | Устаревший вектор не может «воскресить» запись; пересборка из PG | перепроверка в `MemoryService.retrieve`, `rebuild_index`, `cli reindex-memory` | eval-13/dev-13 (`stale_vector_memory`) |
| 4 | Политика конкурентных запросов в одном диалоге (409); частичный ответ никогда не попадает в историю | частичный уникальный индекс; коммит только по завершении | `test_same_dialog_conflict_other_dialogs_parallel`, `test_cancel_marks_request_and_keeps_history_clean` |
| 5 | SSE: служебные события отдельно от текста; id запроса и состояния | `agent/app.py` | `test_sse_flow_tool_and_trace` |
| 5 | Разрыв соединения → цикл останавливается | `stream()` finally → task.cancel | `make faults-demo` → `disconnect` |
| 5 | 429 / 5xx / таймаут / некорректный вызов инструмента / недоступное векторное хранилище / HTTP-ошибка инструмента / потерянная запись / отмена клиентом | `llm.py`, `domain_client.py`, `rag.py`, сбои в `domain/app.py` | `test_llm_*`, `test_broken_stream_is_not_glued`, `test_deadline_limits_request`, `test_vector_store_down`, `test_lost_write_*`, `make faults-demo` |
| 5 | Область действия idempotency_key, несовпадение → 409, частичные генерации не склеиваются | `proposals.py`, `app.py`, событие `reset` | `test_chat_idempotency_key`, `test_proposal_confirmation_and_idempotency` |
| 5 | Бюджеты: вызовы LLM, вход, выход, инструменты, длительность, параллельность; оценка стоимости; до / между / после | `configs/*.yaml budget`, `orchestrator.py`, `context.py` | таблица в REPORT §2 |
| 6 | OTel → Jaeger; одна трасса на запрос через все этапы | `common/tracing.py`, спаны в `orchestrator.py` | `artifacts/traces/*.json` |
| 6 | Атрибуты вызова LLM, снимок контекста с маскированием | `call_llm` | JSON трасс, таблица `llm_calls` |
| 6 | TTFT для пользователя / для каждого вызова LLM, длительности, доли ошибок/отмен/повторов/срабатываний лимитов, токены, стоимость | `requests`, `llm_calls`, `eval/scoring.py`, `eval/load.py` | `ops` в eval `summary.json`, сводки нагрузки |
| 6 | Разобраны четыре трассы | — | REPORT §7 |
| 7 | Baseline и candidate с одним изменением; гипотеза и критерии до финального прогона | `configs/`, `reports/EXPERIMENT.md`, `configs/release_criteria.yaml` | `reports/EXPERIMENT.md`, зафиксирован 2026-12-15 до финальных прогонов (история схлопнута перед публикацией) |
| 7 | ≥12 собственных сценариев (доступ ×2, память ×2, повторы ×2, инъекции ×2) | `data/cases_custom.jsonl` (18, поле `detects`) | `test_data_fixtures_valid` |
| 7 | Поиск, ответ, инструменты, память, сценарий целиком, эксплуатация | `eval/run.py`, `eval/scoring.py` | REPORT §5–6 |
| 7 | LLM-судья зафиксирован, 12+ ручных проверок | `configs/judge.yaml`, `prompts/judge_v1.md` | `artifacts/eval/manual_review.jsonl` (14) |
| 7 | ≥2 попытки на конфиг, расхождения между прогонами | `--attempts 2` | `by_attempt`, `run_to_run_flips` |
| 7 | Нагрузка 1/4/8 × 30 после прогрева; p50/p95, доля успешных, пропускная способность | `eval/load.py` | `artifacts/load/*` |
| 8 | Версии в каждом результате | `requests.config_version/index_version`, eval `manifest.json` | — |
| 8 | Автоматическая проверка перед релизом (функциональные + компактные сценарии), этап с реальной LLM отдельно | `make release-check` (`-m release` + `eval/gate.py`) | `artifacts/release/decision-*.json` |
| 8 | Переключение и откат без потери диалогов | `make switch`, `scripts/rollback_demo.py` | `artifacts/release/rollback-*.json` |
| 8 | Решение о релизе | — | REPORT §8 |
