"""Attach the scheduler claim before agent and runtime spans enter the same batch."""

from __future__ import annotations

import logging
import weakref

from marie.instrumentation.tenant_scope import (
    TelemetryScope,
    current_telemetry_scope,
    scoped_attributes,
    using_telemetry_scope,
)
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

_LOG = logging.getLogger(__name__)


class ClaimSpanProcessor(SpanProcessor):
    """Keep infrastructure spans unmarked even when a job is active."""

    def __init__(self, output: SpanProcessor) -> None:
        self.output = output
        self._claims: dict[tuple[int, int], TelemetryScope] = {}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        scope = current_telemetry_scope()
        if scope and span.instrumentation_scope.name in (
            'marie.agent.runtime',
            'marie.agent.tools',
        ):
            context = span.get_span_context()
            key = (context.trace_id, context.span_id)
            self._claims[key] = scope
            weakref.finalize(span, self._claims.pop, key, None)
        self.output.on_start(span, parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        key = (span.context.trace_id, span.context.span_id)
        scope = self._claims.pop(key, None)
        if scope is None:
            self.output.on_end(span)
            return
        if current_telemetry_scope() not in (None, scope):
            _LOG.warning('Discarded agent span ending under a different claim')
            return
        with using_telemetry_scope(scope):
            resource = Resource(
                {
                    **scoped_attributes(span.resource.attributes),
                    'marie.visibility': 'application',
                },
                schema_url=span.resource.schema_url,
            )
            attributes = scoped_attributes(span.attributes)
        self.output.on_end(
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

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self.output.force_flush(timeout_millis)

    def shutdown(self) -> None:
        self.output.shutdown()
