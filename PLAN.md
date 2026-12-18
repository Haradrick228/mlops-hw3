# ПЛАН — пункт ASSIGNMENT.md → модуль → проверка

Стек (compose-проект `mlopshw3`, метка `aos=1`): `app` (агент на FastAPI, SSE), `domain` (HTTP API NimbusDesk на FastAPI), `postgres` (образ pgvector используется как обычный PG: БД `nimbus_app`, `nimbus_domain`), `qdrant` (векторы: `kb_chunks`, `user_memory`), `jaeger` (трассы OTLP, хранилище badger на томе).
LLM: DeepSeek (`deepseek-flash`, OpenAI-совместимый, streaming + function calling). Фейковый провайдер для тестов и имитации сбоев.

| # | Требование | Модуль | Проверка / подтверждение |
|---|---|---|---|
| 1 | make up/health/seed/test/eval/load/down/clean, зафиксированные зависимости и образы, версионируемый конфиг | `Makefile`, `docker-compose.yml`, `uv.lock`, `configs/*.yaml` | `make up && make seed && make seed && make health`; чистый клон у проверяющего |
| 1 | перезапуск сохраняет диалоги | том PG | `tests/integration` + `scripts/rollback_demo.py` |
| 2 | чанкинг, эмбеддинги, doc_id/version/chunk_id/scope, идемпотентная переиндексация, устаревшие исключаются | `nimbus/agent/rag.py` | `tests/test_rag.py`, `make demo-docupdate` |
| 2 | фильтр доступа до LLM, цитирование doc@version, политика при недостатке данных | `rag.py`, `orchestrator.py`, промпты | категории eval rag/unknown/conflict/access |
| 2 | трасса: попадания, оценки, фильтры, версия индекса, состав контекста; порядок урезания контекста по бюджету | `context.py`, `tracing.py` | экспорт из Jaeger `artifacts/traces/*.json` |
| 3 | 5 инструментов, типизированные схемы, валидация, управляемые ошибки, никаких произвольных SQL/URL/shell | `nimbus/agent/tools.py` | `tests/test_tools.py` |
| 3 | доверенная идентичность (непрозрачные токены), роли user/operator, доступ к чужому тенанту запрещён | `domain_api/app.py`, `agent/auth.py` | тесты + кейсы eval по доступу |
| 3 | предложение → явное подтверждение, привязанное к пользователю+содержимому+id; правка → новое подтверждение | `agent/proposals.py` | тесты + кейсы eval по действиям |
| 3 | лимит шагов, лимит повторных вызовов | `agent/budget.py` | тесты (зацикливание на фейковой LLM) |
| 4 | диалоги/сообщения/запросы в PG; CRUD памяти, версии, tombstone; перепроверка векторов по PG; переиндексация из PG | `agent/memory.py`, `agent/db.py` | тесты + кейсы eval по памяти (сбой устаревшего вектора) |
| 4 | конкурентные запросы в одном диалоге → конфликт 409; частичные ответы никогда не попадают в историю | `agent/app.py`, `db.py` | тесты |
| 5 | SSE: служебные события отдельно от текстовых дельт; состояния запроса; разрыв соединения → отмена | `agent/app.py`, `orchestrator.py` | тесты |
| 5 | повторы при 429/5xx/таймауте с дедлайном; HTTP-ошибки инструментов; недоступное векторное хранилище; потерянная запись; область действия ключа идемпотентности и конфликты | `llm.py`, `domain_client.py`, `domain_api` | `tests/test_faults.py` (фейк, без платных вызовов) |
| 5 | бюджеты: вызовы LLM, входные токены, максимум выхода, вызовы инструментов, дедлайн, параллельность; оценка стоимости | `budget.py`, `pricing.py` | тесты + таблица в отчёте до/между/после |
| 6 | OTel → Jaeger; спаны для history/memory/rag/llm/tool/stream/commit; атрибуты LLM; снимок контекста с маскированием | `tracing.py` | экспорт `make traces`; отчёт §7 |
| 6 | TTFT для пользователя, TTFT для каждого вызова LLM, длительности, доли ошибок/отмен/повторов/срабатываний лимитов, токены, стоимость | таблица `requests`, `eval/metrics.py` | `artifacts/eval/*/summary.json`, результаты нагрузки |
| 7 | baseline vs candidate (одно изменение: dense → гибрид BM25+dense через RRF), ≥2 прогона, 12+ собственных кейсов, судья + 12 ручных проверок, нагрузка 1/4/8×30 | `nimbus/eval/*`, `data/cases_custom.jsonl` | `artifacts/eval`, `artifacts/load`, `reports/REPORT.md` |
| 8 | версии в каждом результате; гейт релиза; переключение + откат без потери диалогов | `eval/gate.py`, `scripts/rollback_demo.py` | `make release-check`, `artifacts/release/*` |
