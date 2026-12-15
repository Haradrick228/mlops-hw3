-- one Postgres instance, separate databases per purpose:
--   nimbus_app    : agent state (dialogs, messages, requests, audit, proposals, memory source of truth, KB registry)
--   nimbus_domain : the NimbusDesk domain HTTP service (accounts, statuses, tickets, idempotency)
create database nimbus_app;
create database nimbus_domain;
