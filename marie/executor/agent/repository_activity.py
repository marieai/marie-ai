"""Attempt-local observations for saved agents. Do not export prompts or arguments."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic, time

from marie.instrumentation.context import submission_trace_links
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import Span, StatusCode

from marie.executor.agent.repository_progress import current_run, elapsed_ms
from marie.executor.agent.repository_review import (
    ReviewPending,
    ToolReview,
    pending_call,
)
from marie.executor.agent.repository_tracing import agent_tracer
from marie.executor.agent.sandbox_provider import Allocation


def run_attributes(item: Allocation) -> dict[str, str]:
    claim = item.claim.claim_input
    attributes = {
        'marie.organization_id': str(claim.organization_id),
        'marie.job_id': str(claim.job_id),
        'marie.run_attempt_id': str(claim.run_attempt_id),
        'marie.agent_id': str(item.binding.target.agent_id),
    }
    if item.dag_id:
        attributes['marie.dag_id'] = item.dag_id
    # Only a validated AgentTurn spans multiple DAGs. Workflow agents stay DAG-scoped.
    run = current_run.get()
    session_id = (run.session_id if run else None) or item.dag_id
    if session_id:
        attributes['session.id'] = session_id
    return attributes


@contextmanager
def invocation_span(item: Allocation) -> Iterator[Span]:
    """Link each independent attempt to its submission and active transport."""
    links = submission_trace_links(getattr(item, 'submission_trace_context', None))
    parent = trace.get_current_span().get_span_context()
    if parent.is_valid and all(
        (link.context.trace_id, link.context.span_id)
        != (parent.trace_id, parent.span_id)
        for link in links
    ):
        links.append(trace.Link(parent, attributes={'marie.link.kind': 'transport'}))
    with agent_tracer('marie.agent.runtime').start_as_current_span(
        'agent.invoke',
        context=Context(),
        links=links,
        attributes={**run_attributes(item), 'openinference.span.kind': 'AGENT'},
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        run = current_run.get()
        if run:
            run.attributes = run_attributes(item)
            if span.is_recording():
                run.trace_id = trace.format_trace_id(span.get_span_context().trace_id)
            if run.model_id:
                span.set_attribute('llm.model_name', run.model_id)
        span.add_event('agent.invocation.start')
        try:
            yield span
            if run:
                if run.boot_ms is not None:
                    span.set_attribute('marie.sandbox.boot_ms', run.boot_ms)
                if run.first_request_ms is not None:
                    span.set_attribute(
                        'marie.sandbox.ready_to_model_ms', run.first_request_ms
                    )
        except (Exception, asyncio.CancelledError) as exc:
            span.add_event('agent.invocation.failed')
            span.set_status(StatusCode.ERROR, type(exc).__name__)
            raise


class ToolActivity:
    def __init__(self, item: Allocation, review: ToolReview | None) -> None:
        self.review = review
        self.attributes = run_attributes(item)
        self.invocation = trace.get_current_span()
        self.pending: tuple[str, Span] | None = None
        self.seen: set[str] = set()
        self.usage: dict[str, int] = {}
        self.tool: tuple[str, float, int, str, bool] | None = None

    def started_tool(self, binding: str, call_id: str, *, mcp: bool = False) -> None:
        if run := current_run.get():
            run.tool_calls += 1
            run.stage = 'tool'
            run.logger.info('[agent] Tool started name=%s', binding)
            self.tool = (binding, monotonic(), round(time() * 1000), call_id, mcp)

    def finished_tool(self, status: str) -> None:
        if self.tool and (run := current_run.get()):
            binding, started, timestamp, call_id, mcp = self.tool
            self.tool = None
            duration = elapsed_ms(started)
            if len(run.tool_timings) < 256:
                run.tool_timings.append(
                    {
                        'callId': call_id,
                        'name': binding,
                        'source': 'mcp' if mcp else 'builtin',
                        'startedAtMs': timestamp,
                        'durationMs': duration,
                        'success': status == 'success',
                    }
                )
            run.logger.info(
                '[agent] Tool finished name=%s status=%s duration_ms=%d',
                binding,
                status,
                duration,
            )
            run.stage = 'execution'

    def begin(self, call_id: str, identity: str) -> Span:
        if self.pending or call_id in self.seen:
            raise PermissionError('Repeated call or missing Box receipt')
        self.seen.add(call_id)
        span = agent_tracer('marie.agent.tools').start_span(
            'agent.tool.dispatch',
            context=trace.set_span_in_context(self.invocation),
            attributes={
                'openinference.span.kind': 'TOOL',
                **self.attributes,
                'marie.tool_id': identity,
                'marie.tool_call_id': call_id,
            },
        )
        if (
            self.review
            and self.review.call
            and self.review.approved_visit == self.review.visit_id
            and self.review.call['tool_use_id'] == call_id
            and self.review.call['tool_id'] == identity
        ):
            span.add_event('agent.tool.resumed')
        else:
            span.add_event('agent.tool.proposed')
        return span

    def reject(self) -> None:
        """Record the review outcome even though Strands skips the tool callback."""
        if not self.review or not self.review.call:
            raise PermissionError('Missing reviewed tool call')
        call = self.review.call
        span = self.begin(call['tool_use_id'], call['tool_id'])
        span.set_attribute('tool.name', call['name'])
        span.add_event('agent.tool.decision', {'decision': 'reject'})
        span.add_event('agent.tool.result', {'status': 'rejected'})
        if run := current_run.get():
            run.logger.info('[agent] Tool rejected name=%s', call['name'])
        span.end()

    def observe(self, event: dict, *, rollup: bool = False) -> None:
        if 'receipt' in event:
            if not self.pending or self.pending[0] != event['receipt']:
                raise ValueError('Unexpected Box receipt')
            self.finish(event['status'])
            return
        if self.pending:
            raise PermissionError('Missing Box receipt')
        run = current_run.get()
        usage = event['usage']
        for key, attr in (
            ('inputTokens', 'prompt'),
            ('outputTokens', 'completion'),
            ('totalTokens', 'total'),
        ):
            if key in usage:
                # Child tokens already counted when the guest reported them.
                if run and not rollup:
                    run.usage[key] = run.usage.get(key, 0) + usage[key]
                self.usage[key] = self.usage.get(key, 0) + usage[key]
                self.invocation.set_attribute(
                    f'llm.token_count.{attr}', self.usage[key]
                )
        if 'checkpoint' in event:
            if self.review is None:
                raise PermissionError('Unexpected agent interruption')
            call = pending_call(event['checkpoint'], self.review.grants)
            proposal = self.begin(call['tool_use_id'], call['tool_id'])
            proposal.set_attribute('tool.name', call['name'])
            proposal.add_event('agent.tool.decision', {'decision': 'waiting'})
            proposal.end()
            if run:
                run.logger.info('[agent] Tool awaiting approval name=%s', call['name'])
            raise ReviewPending(event['checkpoint'], self.review)

    def finish(self, status: str) -> None:
        if self.pending:
            self.finished_tool(status)
            _, span = self.pending
            self.pending = None
            span.add_event('agent.tool.result', {'status': status})
            span.set_status(StatusCode.OK if status == 'success' else StatusCode.ERROR)
            span.end()
