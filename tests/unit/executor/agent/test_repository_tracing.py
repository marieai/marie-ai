"""One exporter batches scoped workloads alongside infrastructure spans."""

from uuid import uuid4

from marie.instrumentation.tenant_scope import TelemetryScope, using_telemetry_scope
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from marie.serve.instrumentation.scoped_traces import ClaimSpanProcessor


def test_seal_claim_before_batching() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(ClaimSpanProcessor(BatchSpanProcessor(exporter)))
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
        assert len(spans) == 3
        batch = encode_spans(spans)
        assert len(batch.resource_spans) == 3
        assert 'marie.visibility' not in spans[-1].resource.attributes
        for resource, scope in zip(batch.resource_spans, scopes):
            span = resource.scope_spans[0].spans[0]
            assert 'spoofed' not in str(span)
            assert any(
                a.key == 'marie.visibility' and a.value.string_value == 'application'
                for a in resource.resource.attributes
            )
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


def test_async_end_cannot_change_verified_scope() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(ClaimSpanProcessor(BatchSpanProcessor(exporter)))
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
        unmarked, span = exporter.get_finished_spans()
        assert "marie.visibility" not in unmarked.resource.attributes
        assert span.name == 'delayed'
        assert (
            span.resource.attributes['marie.organization_id'] == scope.organization_id
        )
    finally:
        provider.shutdown()
