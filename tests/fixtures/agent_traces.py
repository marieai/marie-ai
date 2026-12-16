"""Capture worker OTLP spans without configuring the process-wide provider."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@pytest.fixture
def agent_traces(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, 'get_tracer', provider.get_tracer)
    try:
        yield exporter
    finally:
        provider.shutdown()


def export_attempts(exporter: InMemorySpanExporter) -> None:
    """Optionally pass complete attempts to Studio's disposable ClickHouse test."""
    directory = os.environ.get('MARIE_TEST_AGENT_TRACE_DIR')
    if not directory:
        return
    finished = exporter.get_finished_spans()
    for root in finished:
        if root.name == 'agent.invoke':
            spans = [s for s in finished if s.context.trace_id == root.context.trace_id]
            path = Path(directory) / f'{root.context.trace_id:032x}.json'
            path.write_text(_otlp_json(spans))


def _otlp_json(spans: list[ReadableSpan]) -> str:
    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    payload = MessageToDict(encode_spans(spans), use_integers_for_enums=True)
    # OTLP JSON uses hex identifiers, protobuf JSON uses base64.
    for resource in payload['resourceSpans']:
        for group in resource['scopeSpans']:
            for span in group['spans']:
                for entry in [span, *span.get('links', [])]:
                    for field in ('traceId', 'spanId', 'parentSpanId'):
                        if field in entry:
                            entry[field] = base64.b64decode(entry[field]).hex()
    return json.dumps(payload)
