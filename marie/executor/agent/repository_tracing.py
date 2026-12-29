"""Write scheduler-owned agent spans without trusting shared OTLP attributes."""

from __future__ import annotations

import json
import logging
import os
import ssl
import weakref
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import httpx
from google.protobuf.message import DecodeError
from marie.instrumentation.tenant_scope import (
    TelemetryScope,
    current_telemetry_scope,
    scoped_attributes,
    using_telemetry_scope,
)
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceResponse,
)
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

_LOG = logging.getLogger(__name__)


class _AgentExporter(SpanExporter):
    def __init__(self, url: str, token: str, ca_file: str | None = None) -> None:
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
            or target.path != '/'
            or not token.strip()
        ):
            raise ValueError('Invalid agent trace destination')
        self.client = httpx.Client(
            headers={
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/x-protobuf',
            },
            # Only retry connection establishment. A lost reply may follow a commit.
            transport=httpx.HTTPTransport(
                retries=1,
                trust_env=False,
                verify=ssl.create_default_context(cafile=ca_file),
            ),
            timeout=10,
            trust_env=False,
            follow_redirects=False,
        )
        self.target = target.join('/v1/traces')

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            response = self.client.post(
                self.target,
                content=encode_spans(spans).SerializeToString(),
            )
            response.raise_for_status()
            if (
                response.status_code != 200
                or response.headers.get('content-type', '').split(';')[0]
                != 'application/x-protobuf'
            ):
                return SpanExportResult.FAILURE
            result = ExportTraceServiceResponse.FromString(response.content)
            rejected = result.partial_success.rejected_spans
            if rejected:
                _LOG.warning('Agent Collector rejected %d spans', rejected)
                return SpanExportResult.FAILURE
            return SpanExportResult.SUCCESS
        except (httpx.HTTPError, DecodeError, ValueError, TypeError) as exc:
            _LOG.warning(
                'Agent trace export failed count=%d error=%s',
                len(spans),
                type(exc).__name__,
            )
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        self.client.close()


class _ClaimBatch(BatchSpanProcessor):
    def __init__(self, exporter: SpanExporter, max_export_batch_size: int = 64) -> None:
        super().__init__(exporter, max_export_batch_size=max_export_batch_size)
        self._claims: dict[tuple[int, int], TelemetryScope] = {}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        scope = current_telemetry_scope()
        if scope is None:
            return
        context = span.get_span_context()
        key = (context.trace_id, context.span_id)
        self._claims[key] = scope
        # An abandoned span may be collected without invoking on_end.
        weakref.finalize(span, self._claims.pop, key, None)

    def on_end(self, span: ReadableSpan) -> None:
        key = (span.context.trace_id, span.context.span_id)
        scope = self._claims.pop(key, None)
        if scope is None:
            return
        if current_telemetry_scope() not in (None, scope):
            _LOG.warning('Discarded agent span ending under a different claim')
            return
        with using_telemetry_scope(scope):
            resource = Resource(
                scoped_attributes(span.resource.attributes),
                schema_url=span.resource.schema_url,
            )
            attributes = scoped_attributes(span.attributes)
        super().on_end(
            ReadableSpan(
                name=span.name,
                context=span.context,
                parent=span.parent,
                resource=resource,
                attributes=attributes,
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
        config = json.load(source)
        if (
            not isinstance(config, dict)
            or not {'url', 'token'} <= config.keys()
            or config.keys() - {'url', 'token', 'ca_file'}
            or not all(isinstance(v, str) and v.strip() for v in config.values())
        ):
            raise ValueError('Agent trace writer requires Collector url and token')
        exporter = _AgentExporter(**config)
    # Only the saved-agent instrumentation uses this provider. No OTLP
    # receiver, general application spans or client headers can select it.
    provider = TracerProvider(resource=trace.get_tracer_provider().resource)
    provider.add_span_processor(_ClaimBatch(exporter, max_export_batch_size=64))
    return provider


def configure_agent_tracing() -> None:
    """Check an explicit writer configuration before accepting agent jobs."""
    path = os.environ.get('MARIE_AGENT_TRACE_WRITER')
    if not path:
        if isinstance(trace.get_tracer_provider(), TracerProvider):
            _LOG.warning(
                'Saved-agent spans disabled: configure MARIE_AGENT_TRACE_WRITER'
            )
        return
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        raise RuntimeError('Agent trace writer requires tracing on AgentExecutor')
    _writer(path)
    _LOG.info('Saved-agent tracing enabled with the scoped OTLP Collector')


def agent_tracer(name: str) -> trace.Tracer:
    """Route claimed spans once, leaving other instrumentation on the collector."""
    if current_telemetry_scope() is None:
        return trace.get_tracer(name)
    path = os.environ.get('MARIE_AGENT_TRACE_WRITER')
    if not path or not isinstance(trace.get_tracer_provider(), TracerProvider):
        return trace.NoOpTracer()
    return _writer(path).get_tracer(name)
