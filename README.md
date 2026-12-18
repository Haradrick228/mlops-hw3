# Агент поддержки NimbusDesk — MLOps HW3

Агент поддержки для вымышленного сервиса NimbusDesk: версионируемый RAG с областями доступа, пять инструментов
за отдельным HTTP-сервисом, PostgreSQL + Qdrant, долговременная память пользователя, поток SSE, повторы,
идемпотентность и бюджеты, трассировка OpenTelemetry в Jaeger, контур оценки с LLM-судьёй,
генератор нагрузки, гейт релиза и сравнение baseline и candidate.

- Задание: [ASSIGNMENT.md](ASSIGNMENT.md). Соответствие каждого требования коду и проверкам: [PLAN.md](PLAN.md), [CHECKLIST.md](CHECKLIST.md).
- Отчёт: [reports/REPORT.md](reports/REPORT.md). Сценарий живой демонстрации: [reports/DEMO.md](reports/DEMO.md).

## Архитектура

| Сервис (compose-проект `mlopshw3`) | Образ (зафиксирован) | Назначение | Порт на хосте |
|---|---|---|---|
| `app` | `mlopshw3/nimbus:1.0.0` (собирается, `python:3.12.12-slim-bookworm`) | API агента, SSE, оркестрация | 127.0.0.1:28080 |
| `domain` | тот же образ | HTTP API NimbusDesk поверх `service_state.json`: аккаунты, статусы, тикеты, идемпотентное создание | 127.0.0.1:28081 |
| `postgres` | `postgres:17.6-alpine` | БД `nimbus_app` (диалоги, сообщения, запросы, аудит, предложения, источник истины для памяти, реестр базы знаний); БД `nimbus_domain` (состояние предметной области) | 127.0.0.1:28432 |
| `qdrant` | `qdrant/qdrant:v1.17.0` | только векторы: `kb_chunks` (документы), `user_memory` (индекс памяти) | 127.0.0.1:28633 |
| `jaeger` | `jaegertracing/all-in-one:1.76.0` (хранилище Badger на томе) | просмотр трасс (OTLP/HTTP) | 127.0.0.1:28686 |

Все контейнеры, тома, сеть и собранный образ помечены меткой `aos=1` и относятся к compose-проекту `mlopshw3`.
Сеть использует явно заданную подсеть `10.231.77.0/24`. Её можно переопределить через `MLOPSHW3_SUBNET`.

Структура кода: `src/nimbus/agent` (API, оркестратор, RAG, память, инструменты, предложения, LLM-провайдеры),
`src/nimbus/domain` (доменный сервис), `src/nimbus/eval` (прогон сценариев, судья, подсчёт метрик, нагрузка, гейт),
`configs/` (версионируемые конфиги агента, промпты, судья, критерии релиза), `tests/` (офлайн-проверки).

### Модель

DeepSeek `deepseek-flash` (DeepSeek-V4.1-Flash) через OpenAI-совместимый API. Агенту нужны следующие возможности модели:

- потоковая выдача (SSE);
- нативный function calling;
- контекст не меньше 8k токенов. Агент ограничивает вход 6000 токенов (по оценке) и выход 600 токенами на один вызов.

Локальная модель не нужна, поэтому профиля с GPU нет.

Ключ читается только из переменной окружения `DEEPSEEK_API_KEY` и никогда не хранится в репозитории.
Без него работают все офлайн-части (`make up/seed/health/test`), а `make health` показывает статус LLM как `unconfigured`.

## Запуск с чистого клона

Требования: Docker с compose v2, GNU make и [uv](https://docs.astral.sh/uv/). uv используется для eval/load на хосте и сам скачивает Python 3.12.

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

| Команда | Поведение |
|---|---|
| `make up` | Собирает и запускает сервисы. Именованные тома `mlopshw3_pgdata`, `mlopshw3_qdrant` и `mlopshw3_jaeger` сохраняют данные между `down`/`up`. |
| `make health` | Проверяет обязательные зависимости (ненулевой код выхода, если какая-то недоступна). Доступность LLM выводится отдельной строкой. |
| `make seed` | Идемпотентна. Справочные данные записываются через upsert, а начальные тикеты вставляются, только если их ещё нет. Тикеты, созданные позже, не затрагиваются. У чанков базы знаний детерминированные id, поэтому повторная индексация той же версии ничего не добавляет. |
| `make test` | Запускает `pytest` в одноразовом контейнере на тестовых базах `nimbus_test_*` и коллекциях Qdrant `test_*`. Сетевых обращений к LLM нет. |
| `make eval CONFIG=…` | Переключает запущенное приложение на указанный конфиг, затем прогоняет `data/cases_eval.jsonl` и `data/cases_custom.jsonl`. Каждая попытка выполняется в изолированном пространстве имён. |
| `make load CONFIG=… CONCURRENCY=N` | Делает 3 прогревочных запроса (они так и помечены), затем 30 замеряемых запросов фиксированного состава. Сохраняет сырые строки и сводку. |
| `make down` | Останавливает сервисы, данные сохраняются. |
| `make clean` | Выполняет `docker compose down -v --remove-orphans`, затем удаляет оставшиеся тома `mlopshw3` и образ с тегом `mlopshw3/nimbus:1.0.0`. **Удаляются только данные этого проекта:** контейнеры, три тома `mlopshw3_*` (диалоги, память, тикеты, векторы, трассы), сеть и образ `mlopshw3/nimbus`. Другие проекты не затрагиваются. После этого `make up && make seed` начинает с исходного состояния. |

### Токены и идентификация

`make env` (вызывается из `make up`) записывает в `.env` случайные непрозрачные токены для тестовых пользователей alice, anton, olga и boris (`NIMBUS_TOKENS=user:token,...`). Файл исключён из git.

Доменный сервис сопоставляет токен с тройкой (пользователь, тенант, роль). Агент никогда не берёт идентичность из ответа модели или из текста сообщения.

### Переключение конфига и откат

`make switch CONFIG=candidate` записывает `APP_CONFIG` в `.env` и пересоздаёт только контейнер `app`. Данные остаются в томах.

В каждой строке запроса сохраняются `config_name`, `config_version` (хеш конфига и промпта), `prompt_version`, `model` и `index_version`.

## Заимствованный код (атрибуция)

Адаптировано из собственного репозитория автора с ВКР `vkr-agentic-rag-ru` (MIT):

- reciprocal rank fusion (`vkr_rag/retrieval/rank.py`) → `nimbus/agent/rag.py::rrf`;
- интервал Уилсона и точный тест Макнемара (`vkr_rag/eval/stats.py`) → `nimbus/eval/stats.py`;
- схема наложения YAML-конфига и переменных окружения (`vkr_rag/config.py`) → `nimbus/common/config.py`.

Больше ничего из того проекта не используется.

## Переключатели учебного стенда

`ALLOW_NAMESPACES=true` позволяет eval и тестам изолировать каждый сценарий в собственном пространстве имён через заголовок `X-Namespace`.

`ALLOW_FAULTS=true` включает управляемые сбои, но только в пространствах имён, отличных от стандартного:

- domain `/_faults`: потерянный ответ на запись, 5xx, недоступность;
- app `X-Fault`: `vector_store_down`, `skip_vector_delete`.

В любом реальном развёртывании оба переключателя должны быть выключены.
