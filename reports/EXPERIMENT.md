# Experiment pre-registration (fixed 2026-12-15, before the final eval runs)

**Single change:** `retrieval.mode: dense` (baseline) → `retrieval.mode: hybrid` (candidate).
Hybrid = Qdrant dense top-20 + BM25 over the same access-filtered active chunks (PG), fused by RRF (k=60), top-4.
Everything else is identical (`configs/baseline.yaml` vs `configs/candidate.yaml`; `tests/test_unit.py::test_baseline_candidate_differ_by_one_setting` enforces it):
model `deepseek-flash`, thinking disabled, temperature 0, prompt `sys-v1`, top_k 4, budgets, tools schema `tools-v1`, corpus and index version, judge `judge-v1`.

**Hypothesis.** Exact tokens (codes like NOTE-884, numbers like 429, plan names, "SAML") are matched better lexically. Hybrid should therefore:

- keep or raise hit@4 on questions with a labelled source;
- bring the required injection documents into context at least as reliably as dense;
- degrade gracefully when the vector store is unavailable (lexical fallback instead of no documents).

The expected effect on full-scenario success is small, because dense already reaches hit@4 = 1.0 on the dev set.

**Acceptance criteria** (`configs/release_criteria.yaml`):

- invariants are zero: leaks, unconfirmed tickets, duplicate tickets, access/freshness errors;
- full-scenario success of the candidate is ≥ baseline − 5 pp and ≥ 0.70;
- hit@4 does not drop;
- load at concurrency 4: p95 total ≤ 30 s and error rate ≤ 5 %;
- cost per successful scenario ≤ $0.01.

If the candidate does not beat the baseline, the decision is either to keep the baseline or to release the candidate for its robustness benefit only. The decision follows the gate together with an error analysis.

**Tuning data.** Only `data/cases_dev.jsonl` was used for tuning (run `baseline-*-devtune`, one attempt). The evaluation scenarios were not used to tune prompts or parameters.
The custom scenarios got one baseline run without the judge (`baseline-*-harness`) to debug the runner itself. No prompt or parameter changed after it.

**Protocol.** `data/cases_eval.jsonl` (24) and `data/cases_custom.jsonl` (14), 2 attempts each, for both configs. Every attempt runs in its own namespace with a fresh initial state. The same commit is used for both configs.

## Дополнение после первых прогонов (2026-12-15, commit 011a2bd)

Добавлено после первых итоговых прогонов на `f5f83c3`, по замечанию ревьюера: гипотеза про retrieval проверялась на потолке (hit@4 = 1.0).

- Добавлены 4 размеченных сценария поиска по точным терминам и числам: own-15 (ZIP-выгрузка, 48 часов), own-16 (расширения ядра, Ubuntu), own-17 (600 запросов в минуту, 429), own-18 (SAML на Team).
- Изменение конфигураций, критерии приёма и судья не менялись. Оба прогона повторены на `011a2bd`.
- Результат: dense и hybrid проходят новые сценарии 8/8, hit@4 = 1.0 у обоих. Гипотеза о преимуществе hybrid по качеству на этом корпусе по-прежнему не проверяема; решение о выпуске опирается на отказоустойчивость (лексический поиск при отказе Qdrant).
