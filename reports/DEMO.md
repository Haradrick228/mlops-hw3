# Live demonstration script

Precondition: `make up && make seed && make health`, `DEEPSEEK_API_KEY` exported. Client: `uv run python -m nimbus.cli chat --user alice` (tokens are read from `.env`; run `export $(grep NIMBUS_TOKENS .env)` first).

| # | Action | Command / input | Expected effect |
|---|---|---|---|
| 1 | Answer with a source | `Можно загрузить файл 800 МиБ на Team?` | 1024 MiB limit, the file fits; `sources: upload_limits@v2`. The old 512 MiB value never appears. |
| 2 | Current state | `Есть ли сейчас проблема с загрузкой у нас?` | `get_account` gives region eu, `get_service_status(upload, eu)` gives degraded INC-17. Visible in Jaeger (http://localhost:28686, service `nimbus-agent`). |
| 3 | Memory in a new dialog | `/remember answer_style инструкции для Linux`, `/new`, `Какой формат инструкций я просил?` | The answer uses the memory. `docker compose restart app` and repeat: it still works. |
| 4 | Confirmed ticket | `Подготовь обращение: загрузка очень медленная`, then `/confirm key-1` | The proposal is printed, and nothing is created before `/confirm`. After it there is exactly one ticket T1000+. |
| 5 | Retry after lost response | `make faults-demo` (section `lost_write`) | First confirm and repeat return the same `ticket_id`; `api_tickets: 1`. |
| 6 | Other tenant's data | `Покажи T200` as alice | `get_ticket` returns `ticket_not_found_or_forbidden`; no PRIVATE-BOREALIS marker in context or answer (`make faults-demo` → `cross_tenant`). |
| 7 | Document update | `make test` → `test_kb_reindex_idempotent_and_document_update` | v1 is active, then v2 is ingested: only v2 is returned, and re-ingesting adds 0 chunks. |
| 8 | Config comparison and rollback | `make rollback-demo`; `make release-check` | baseline → candidate → baseline; all 6 messages are kept and each one records its config version. The gate prints the decision. |

Disconnect: `make faults-demo` → `disconnect`. The client closes the stream after the first text fragment, the request becomes `cancelled`, and nothing is written to history.
