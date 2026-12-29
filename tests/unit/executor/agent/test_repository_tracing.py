"""Scoped span export across the asynchronous batch boundary."""

from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from marie.executor.agent.repository_tracing import (
    _AgentExporter,
    _ClaimBatch,
    _writer,
    agent_tracer,
    configure_agent_tracing,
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
        spans = exporter.get_finished_spans()
        assert len(spans) == 2
        token = str(uuid4())
        writer = _AgentExporter('http://127.0.0.1:4321', token)
        requests: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            response = ExportTraceServiceResponse()
            if len(requests) == 2:
                response.partial_success.rejected_spans = 1
            return httpx.Response(
                200,
                headers={'content-type': 'application/x-protobuf'},
                content=response.SerializeToString(),
            )

        writer.client.close()
        writer.client = httpx.Client(
            transport=httpx.MockTransport(handle), headers=writer.client.headers
        )
        try:
            assert writer.export(spans) == SpanExportResult.SUCCESS
            assert writer.export(spans) == SpanExportResult.FAILURE
        finally:
            writer.shutdown()
        assert len(requests) == 2
        request = requests[0]
        assert str(request.url) == 'http://127.0.0.1:4321/v1/traces'
        assert request.headers['Authorization'] == f'Bearer {token}'
        assert request.headers['Content-Type'] == 'application/x-protobuf'
        batch = ExportTraceServiceRequest.FromString(request.content)
        assert len(batch.resource_spans) == 2
        assert 'spoofed' not in str(batch)
        for resource, scope in zip(batch.resource_spans, scopes):
            span = resource.scope_spans[0].spans[0]
            for attrs in (resource.resource.attributes, span.attributes):
                values = {a.key: a.value for a in attrs}
                assert (
                    values['marie.organization_id'].string_value
                    == scope.organization_id
                )
                assert values['marie.workspace_id'].string_value == scope.workspace_id
                assert values['marie.identity_state'].string_value == 'verified'
                assert values['marie.identity_version'].int_value == 1
            assert span.events[0].name == 'agent.invocation.start'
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
        _AgentExporter(url, str(uuid4()))


def test_claim_never_falls_back_to_public_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from opentelemetry import trace

    monkeypatch.delenv('MARIE_AGENT_TRACE_WRITER', raising=False)
    public = trace.NoOpTracer()
    monkeypatch.setattr(trace, 'get_tracer', lambda name: public)
    assert agent_tracer('test') is public
    with using_telemetry_scope(TelemetryScope(str(uuid4()))):
        assert agent_tracer('test') is not public
    monkeypatch.setenv('MARIE_AGENT_TRACE_WRITER', 'unused')
    monkeypatch.setattr(trace, 'get_tracer_provider', lambda: None)
    with pytest.raises(RuntimeError, match='requires tracing'):
        configure_agent_tracing()


def test_retired_database_config_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / 'writer.json'
    path.write_text('{"url":"https://example.org","user":"","password":""}')
    path.chmod(0o600)
    with pytest.raises(ValueError, match='Collector url and token'):
        _writer(str(path))


def test_async_end_cannot_change_verified_scope() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(_ClaimBatch(exporter))
    tracer = provider.get_tracer('marie.agent.runtime')
    scope = TelemetryScope(str(uuid4()))
    try:
        unclaimed = tracer.start_span('unclaimed')
        with using_telemetry_scope(scope):
            delayed = tracer.start_span('delayed')
            conflict = tracer.start_span('conflict')
            unclaimed.end()
        delayed.end()
        with using_telemetry_scope(TelemetryScope(str(uuid4()))):
            conflict.end()
        provider.force_flush()
        (span,) = exporter.get_finished_spans()
        assert span.name == 'delayed'
        assert (
            span.resource.attributes['marie.organization_id'] == scope.organization_id
        )
    finally:
        provider.shutdown()
