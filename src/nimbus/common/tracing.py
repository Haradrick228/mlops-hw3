"""OpenTelemetry tracing -> OTLP/HTTP -> Jaeger. Secrets never become span attributes: values are
passed through `redact` and only explicit, whitelisted fields are recorded."""

from __future__ import annotations

import json
import re
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

SECRET_RE = re.compile(r"(Bearer\s+\S+|sk-[A-Za-z0-9]{8,}|tok-[A-Za-z0-9-]{8,})")
_configured = False


def setup_tracing(service_name: str, otlp_endpoint: str) -> None:
    global _configured
    if _configured:
        return
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    trace.set_tracer_provider(provider)
    _configured = True


def tracer() -> trace.Tracer:
    return trace.get_tracer("nimbus")


def redact(text: str) -> str:
    return SECRET_RE.sub("[REDACTED]", text)


def attr_json(value: Any, limit: int = 8000) -> str:
    """Span attribute with a JSON snapshot (redacted, truncated)."""
    return redact(json.dumps(value, ensure_ascii=False, default=str))[:limit]


def trace_id_hex(span: trace.Span) -> str:
    return format(span.get_span_context().trace_id, "032x")
