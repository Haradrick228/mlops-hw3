# NimbusDesk support agent — MLOps HW3. Requires: Docker (compose v2), GNU make, uv (for eval/load on the host).
SHELL := /bin/sh
CONFIG ?= baseline
CONCURRENCY ?= 4
ATTEMPTS ?= 2
CASES ?= data/cases_eval.jsonl,data/cases_custom.jsonl
PY ?= uv run --frozen python
COMPOSE := docker compose
export GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)

faults-demo:    ## live fault checks on the running stack (isolated namespace): disconnect, vector store down, lost write, access, conflict
	$(PY) scripts/fault_demo.py

.PHONY: faults-demo env up health seed test eval load load-all down clean switch release-check gate traces demo rollback-demo validate-data

env:            ## create .env with random test tokens if missing
	@$(PY) scripts/init_env.py

up: env         ## build and start everything; existing data (volumes) is kept
	$(COMPOSE) up -d --build --wait

health:         ## app + required dependencies; LLM availability reported separately
	$(COMPOSE) exec -T app python -m nimbus.cli health --url http://localhost:8080

seed:           ## load fixtures; idempotent, never removes tickets created later
	$(COMPOSE) exec -T app python -m nimbus.cli seed

test:           ## offline automated checks (fake LLM, no paid calls, separate test DBs)
	$(COMPOSE) --profile test run --rm tests

switch:         ## switch the running app to CONFIG (baseline|candidate) without touching data
	$(PY) scripts/set_config.py $(CONFIG)
	$(COMPOSE) up -d --wait app

eval: switch    ## real-LLM evaluation of CONFIG (needs DEEPSEEK_API_KEY), results in artifacts/eval/
	$(PY) -m nimbus.eval.run --config $(CONFIG) --cases $(CASES) --attempts $(ATTEMPTS)

load: switch    ## load run at CONCURRENCY (30 measured requests after a marked warm-up)
	$(PY) -m nimbus.eval.load --config $(CONFIG) --concurrency $(CONCURRENCY)

load-all:
	$(MAKE) load CONCURRENCY=1 && $(MAKE) load CONCURRENCY=4 && $(MAKE) load CONCURRENCY=8

release-check:  ## pre-release gate: offline invariants + criteria on saved eval/load results
	$(COMPOSE) --profile test run --rm tests pytest -q -m release tests
	$(PY) -m nimbus.eval.gate --candidate candidate --baseline baseline

rollback-demo:  ## baseline -> candidate -> baseline, dialogs preserved, versions recorded per request
	$(PY) scripts/rollback_demo.py

traces:         ## export selected traces from Jaeger to artifacts/traces/
	$(PY) scripts/export_traces.py

validate-data:
	$(PY) tools/validate_data.py

down:           ## stop services, keep data
	$(COMPOSE) --profile test down

clean:          ## DELETE data of this project only (compose project mlopshw3: its containers, volumes, network, image)
	$(COMPOSE) --profile test down -v --rmi local --remove-orphans
	-docker volume ls -q --filter label=com.docker.compose.project=mlopshw3 | xargs -r docker volume rm
	-docker image ls -q --filter label=com.docker.compose.project=mlopshw3 | sort -u | xargs -r docker image rm
	-docker image rm mlopshw3/nimbus:1.0.0
