"""Write scheduler-owned agent spans without trusting shared OTLP attributes."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import httpx
from marie.instrumentation.tenant_scope import (
    current_telemetry_scope,
    scoped_attributes,
)
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

_LOG = logging.getLogger(__name__)


def _timestamp(ns: int) -> str:
    seconds, nanos = divmod(ns, 10**9)
    stamp = datetime.fromtimestamp(seconds, timezone.utc)
    return f'{stamp:%Y-%m-%d %H:%M:%S}.{nanos:09d}'


def _row(span: ReadableSpan) -> dict:
    attrs = {k: str(v) for k, v in span.attributes.items()}
    return {
        'organization_id': attrs['marie.organization_id'],
        'workspace_id': attrs['marie.workspace_id'],
        'identity_state': attrs['marie.identity_state'],
        'identity_version': int(attrs['marie.identity_version']),
        'Timestamp': _timestamp(span.start_time),
        'TraceId': trace.format_trace_id(span.context.trace_id),
        'SpanId': trace.format_span_id(span.context.span_id),
        'ParentSpanId': trace.format_span_id(span.parent.span_id)
        if span.parent
        else '',
        'SpanName': span.name,
        'SpanKind': span.kind.name.title(),
        'ServiceName': span.resource.attributes.get('service.name', 'marie-executor'),
        'ResourceAttributes': {k: str(v) for k, v in span.resource.attributes.items()},
        'ScopeName': span.instrumentation_scope.name,
        'ScopeVersion': span.instrumentation_scope.version or '',
        'SpanAttributes': attrs,
        'Duration': span.end_time - span.start_time,
        'StatusCode': span.status.status_code.name.title(),
        'StatusMessage': span.status.description or '',
        'Events.Timestamp': [_timestamp(e.timestamp) for e in span.events],
        'Events.Name': [e.name for e in span.events],
        'Events.Attributes': [
            {k: str(v) for k, v in (e.attributes or {}).items()} for e in span.events
        ],
        'Links.TraceId': [
            trace.format_trace_id(l.context.trace_id) for l in span.links
        ],
        'Links.SpanId': [trace.format_span_id(l.context.span_id) for l in span.links],
        'Links.TraceState': [l.context.trace_state.to_header() for l in span.links],
        'Links.Attributes': [
            {k: str(v) for k, v in (l.attributes or {}).items()} for l in span.links
        ],
    }


class _AgentExporter(SpanExporter):
    def __init__(self, url: str, user: str, password: str) -> None:
        target = httpx.URL(url)
        if (
            not target.host
            or (
                target.scheme != 'https'
                and not (
                    target.scheme == 'http'
                    and target.host in ('127.0.0.1', '::1', 'localhost')
                )
            )
            or target.userinfo
            or target.query
            or target.fragment
            or not user
            or not password
        ):
            raise ValueError('Invalid agent trace destination')
        self.client = httpx.Client(
            auth=(user, password), timeout=5, trust_env=False, follow_redirects=False
        )
        self.target = target

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            response = self.client.post(
                self.target,
                params={
                    'query': 'INSERT INTO marie_agent_ingest.spans FORMAT JSONEachRow'
                },
                content=''.join(json.dumps(_row(s)) + '\n' for s in spans),
            )
            response.raise_for_status()
            return SpanExportResult.SUCCESS
        except Exception as exc:
            _LOG.warning(
                'Agent trace export failed count=%d error=%s',
                len(spans),
                type(exc).__name__,
            )
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self.client.close()


class _ClaimBatch(BatchSpanProcessor):
    def on_end(self, span: ReadableSpan) -> None:
        # Seal identity while still inside the claimed attempt. The export
        # thread has no request context and may batch several organizations.
        if current_telemetry_scope() is None:
            return
        super().on_end(
            ReadableSpan(
                name=span.name,
                context=span.context,
                parent=span.parent,
                resource=span.resource,
                attributes=scoped_attributes(span.attributes),
                events=span.events,
                links=span.links,
                kind=span.kind,
                status=span.status,
                start_time=span.start_time,
                end_time=span.end_time,
                instrumentation_scope=span.instrumentation_scope,
            )
        )


@cache
def _writer(path: str) -> TracerProvider:
    with Path(path).open() as source:
        if os.fstat(source.fileno()).st_mode & 0o077:
            raise PermissionError(
                'Agent trace writer configuration must be private (0600)'
            )
        exporter = _AgentExporter(**json.load(source))
    # Only the saved-agent instrumentation uses this provider. No OTLP
    # receiver, general application spans or client headers can select it.
    provider = TracerProvider(resource=trace.get_tracer_provider().resource)
    provider.add_span_processor(_ClaimBatch(exporter, max_export_batch_size=64))
    return provider


def configure_agent_tracing() -> None:
    """Check an explicit writer configuration before accepting agent jobs."""
    path = os.environ.get('MARIE_AGENT_TRACE_WRITER')
    if not path:
        return
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        _LOG.warning('Agent trace writer inactive. Enable tracing on AgentExecutor.')
        return
    _writer(path)
    _LOG.info('Saved-agent tracing enabled with the scoped ClickHouse writer')


def agent_tracer(name: str) -> trace.Tracer:
    """Route claimed spans once, leaving other instrumentation on the collector."""
    path = os.environ.get('MARIE_AGENT_TRACE_WRITER')
    if (
        path
        and current_telemetry_scope()
        and isinstance(trace.get_tracer_provider(), TracerProvider)
    ):
        return _writer(path).get_tracer(name)
    return trace.get_tracer(name)
