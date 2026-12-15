"""Attempt-local observations for saved agents. Do not export prompts or arguments."""

from __future__ import annotations

from typing import Any

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from marie.executor.agent.repository_review import (
    ReviewPending,
    ToolReview,
    pending_call,
)
from marie.executor.agent.sandbox_provider import Allocation


def run_attributes(item: Allocation) -> dict[str, str]:
    claim = item.claim.claim_input
    return {
        'marie.organization_id': str(claim.organization_id),
        'marie.job_id': str(claim.job_id),
        'marie.run_attempt_id': str(claim.run_attempt_id),
        'marie.agent_id': str(item.binding.target.agent_id),
    }


class ToolActivity:
    def __init__(self, item: Allocation, review: ToolReview | None) -> None:
        self.review = review
        self.attributes = run_attributes(item)
        self.pending: tuple[str, Any] | None = None
        self.seen: set[str] = set()

    def begin(self, call_id: str, identity: str) -> Any:
        if self.pending or call_id in self.seen:
            raise PermissionError('Repeated call or missing Box receipt')
        self.seen.add(call_id)
        span = trace.get_tracer('marie.agent.tools').start_span(
            'agent.tool.dispatch',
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
            and self.review.call['tool_use_id'] == call_id
        ):
            span.add_event('agent.tool.resumed')
        else:
            span.add_event('agent.tool.proposed')
        return span

    def observe(self, event: dict) -> None:
        if 'receipt' in event:
            if not self.pending or self.pending[0] != event['receipt']:
                raise ValueError('Unexpected Box receipt')
            self.finish(event['status'])
            return
        if self.pending:
            raise PermissionError('Missing Box receipt')
        span = trace.get_current_span()
        for key, attr in (
            ('inputTokens', 'prompt'),
            ('outputTokens', 'completion'),
            ('totalTokens', 'total'),
        ):
            if key in event['usage']:
                span.set_attribute(f'llm.token_count.{attr}', event['usage'][key])
        if 'checkpoint' in event:
            if self.review is None:
                raise PermissionError('Unexpected agent interruption')
            call = pending_call(event['checkpoint'], self.review.grants)
            proposal = self.begin(call['tool_use_id'], call['tool_id'])
            proposal.set_attribute('tool.name', call['name'])
            proposal.add_event('agent.tool.decision', {'decision': 'waiting'})
            proposal.end()
            raise ReviewPending(event['checkpoint'], self.review)

    def finish(self, status: str) -> None:
        if self.pending:
            _, span = self.pending
            self.pending = None
            span.add_event('agent.tool.result', {'status': status})
            span.set_status(StatusCode.OK if status == 'success' else StatusCode.ERROR)
            span.end()
