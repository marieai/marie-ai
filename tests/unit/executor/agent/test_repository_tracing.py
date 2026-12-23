"""Scoped span export across the asynchronous batch boundary."""

from pathlib import Path
from uuid import uuid4

import pytest
from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from marie.executor.agent.repository_tracing import (
    _AgentExporter,
    _ClaimBatch,
    _row,
    _writer,
)


def test_seal_claim_before_batching() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(_ClaimBatch(exporter))
    tracer = provider.get_tracer('marie.agent.runtime')
    scopes = [TelemetryScope(str(uuid4()), str(uuid4())), TelemetryScope(str(uuid4()))]
    try:
        for scope in [*scopes, None]:
            with (
                using_telemetry_scope(scope),
                tracer.start_as_current_span('agent.invoke') as span,
            ):
                span.set_attribute('marie.organization_id', 'spoofed')
                span.set_attribute('marie.workspace_id', 'spoofed')
                span.set_attribute('marie.identity_state', 'verified')
                span.add_event('agent.invocation.start')
        provider.force_flush()
        rows = [_row(span) for span in exporter.get_finished_spans()]
        assert len(rows) == 2
        for row, scope in zip(rows, scopes):
            assert row['organization_id'] == scope.organization_id
            assert row['workspace_id'] == scope.workspace_id
            assert row['identity_state'] == 'verified' and row['identity_version'] == 1
            assert row['Events.Name'] == ['agent.invocation.start']
            assert 'spoofed' not in str(row)
    finally:
        provider.shutdown()


def test_writer_requires_private_file(tmp_path: Path) -> None:
    path = tmp_path / 'writer.json'
    path.write_text('{}')
    path.chmod(0o644)
    with pytest.raises(PermissionError, match='0600'):
        _writer(str(path))


@pytest.mark.parametrize(
    'url',
    [
        'http://example.org',
        'https://other@example.org',
        'https://example.org/?query=test',
    ],
)
def test_writer_refuses_unsafe_endpoint(url: str) -> None:
    with pytest.raises(ValueError, match='Invalid agent trace destination'):
        _AgentExporter(url, 'test', str(uuid4()))
