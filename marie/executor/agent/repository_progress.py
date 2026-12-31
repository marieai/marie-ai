"""Content-free console progress for one admitted repository-agent attempt."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from logging import Logger
from time import monotonic, time

from httpx import HTTPStatusError
from marie.instrumentation import set_span_input, set_span_output
from marie.instrumentation.tenant_scope import current_telemetry_scope
from openinference.instrumentation import TraceConfig
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from marie.executor.agent.sandbox_provider import Allocation
from marie.executor.agent.skill_router import SkillMatch

current_run: ContextVar[AgentProgress | None] = ContextVar(
    'agent_progress', default=None
)


def record_content(
    span: trace.Span,
    *,
    request: object = None,
    response: object = None,
    tool: bool = False,
) -> None:
    """Attach content only to a recording span in a claimed attempt."""
    run = current_run.get()
    if run and run.private_board:
        return
    if not span.is_recording() or current_telemetry_scope() is None:
        return
    privacy = TraceConfig()
    if tool and privacy.hide_llm_tools:
        return
    if request is not None and not (
        privacy.hide_inputs
        or privacy.hide_input_text
        or privacy.hide_input_messages
        or privacy.hide_prompts
    ):
        set_span_input(span, request)
    if response is not None and not (
        privacy.hide_outputs
        or privacy.hide_output_text
        or privacy.hide_output_messages
        or privacy.hide_choices
    ):
        set_span_output(span, response)


def _model_messages(body: bytes, *, reply: bool = False) -> list[dict] | None:
    # Read chat messages only. Transport envelopes and provider metadata are private.
    try:
        data = json.loads(body)
        messages = (
            [choice['message'] for choice in data['choices']]
            if reply
            else data['messages']
        )
        if not isinstance(messages, list):
            return None
        privacy = TraceConfig()
        result = []
        for message in messages:
            role = message['role']
            # History can replay earlier outputs and tool results as model input.
            if role == 'tool' and privacy.hide_llm_tools:
                continue
            if (
                not reply
                and role in ('assistant', 'tool')
                and (
                    privacy.hide_outputs
                    or privacy.hide_output_messages
                    or privacy.hide_output_text
                    or privacy.hide_choices
                )
            ):
                continue
            entry = {'role': role, 'content': message.get('content')}
            if not privacy.hide_llm_tools:
                for key in ('tool_calls', 'tool_call_id', 'name'):
                    if key in message:
                        entry[key] = message[key]
                # Function arguments arrive as JSON text. Decode before key redaction.
                for call in entry.get('tool_calls') or []:
                    function = call['function']
                    if isinstance(function.get('arguments'), str):
                        function['arguments'] = json.loads(
                            function['arguments'] or '{}'
                        )
                if role == 'tool' and isinstance(entry['content'], str):
                    try:
                        entry['content'] = json.loads(entry['content'])
                    except ValueError:
                        pass
            result.append(entry)
        return result
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        return None


def elapsed_ms(start: float) -> int:
    return round((monotonic() - start) * 1000)


@dataclass
class AgentProgress:
    logger: Logger
    started: float = field(default_factory=monotonic)
    stage: str = 'admission'
    model_calls: int = 0
    tool_calls: int = 0
    usage: dict[str, int] = field(default_factory=dict)

    attributes: dict[str, str] = field(default_factory=dict)
    private_board: bool = False
    session_id: str | None = None
    trace_id: str | None = None
    invocation: trace.Span | None = field(default=None, repr=False)
    model_id: str | None = None
    skills: dict[str, str] = field(default_factory=dict, repr=False)
    match: SkillMatch | None = None
    boot_ms: int | None = None
    ready_at: float | None = None
    first_request_ms: int | None = None
    model_ms: list[int] = field(default_factory=list)
    model_started_ms: list[int] = field(default_factory=list)
    tool_timings: list[dict] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list, repr=False)
    member_spans: dict[str, trace.Span] = field(default_factory=dict, repr=False)

    def metrics(self) -> dict:
        """Persist timings and routing evidence without request or response text."""
        metrics = {}
        if self.trace_id:
            metrics['traceId'] = self.trace_id
        if self.boot_ms is not None:
            metrics['bootMs'] = self.boot_ms
        if self.first_request_ms is not None:
            metrics['readyToModelMs'] = self.first_request_ms
        if self.model_ms:
            metrics['modelMs'] = self.model_ms
            metrics['modelStartedAtMs'] = self.model_started_ms
        if self.searches:
            # A missing private projection must never fall back to raw model history.
            metrics['searchDetailsVersion'] = 1
        if self.tool_timings:
            metrics['toolTimings'] = self.tool_timings
        if self.usage:
            metrics['usage'] = self.usage
        if self.match:
            metrics['skill'] = {
                'name': self.match.name,
                'method': self.match.method,
                'score': self.match.score,
            }
        return metrics

    def record_skill(
        self,
        name: str,
        method: str,
        *,
        score: float | None = None,
        call_id: str | None = None,
        started: int | None = None,
        visit_id: str | None = None,
    ) -> None:
        """Record selection or a validated in-guest receipt without instructions."""
        with trace.get_tracer('marie.agent.runtime').start_as_current_span(
            'agent.skill.activate',
            context=trace.set_span_in_context(self.member_spans[visit_id])
            if visit_id
            else None,
            start_time=started,
            attributes={
                **self.attributes,
                'openinference.span.kind': 'CHAIN',
                'marie.skill.name': name,
                'marie.skill.method': method,
            },
        ) as span:
            if visit_id:
                span.set_attribute('marie.visit_id', visit_id)
            if score is not None:
                span.set_attribute('marie.skill.score', score)
            if call_id:
                span.set_attribute('marie.tool_call_id', call_id)
            span.set_status(StatusCode.OK)

    async def relay_model(
        self,
        complete: Callable[[str, bytes], Awaitable[bytes]],
        selected: str,
        body: bytes,
    ) -> bytes:
        """Trace a request with the currently admitted participant's model."""
        return await self.relay(partial(complete, selected), body, model=selected)

    async def relay(
        self,
        complete: Callable[[bytes], Awaitable[bytes]],
        body: bytes,
        *,
        model: str | None = None,
    ) -> bytes:
        if not self.model_calls and self.ready_at is not None:
            self.first_request_ms = elapsed_ms(self.ready_at)
        self.model_calls += 1
        self.stage = 'model'
        self.logger.info('[agent] Model request #%d', self.model_calls)
        start = monotonic()
        self.model_started_ms.append(round(time() * 1000))
        visit = next(reversed(self.member_spans), None)
        with trace.get_tracer('marie.agent.runtime').start_as_current_span(
            'agent.model.call',
            context=trace.set_span_in_context(self.member_spans[visit])
            if visit
            else None,
            attributes={
                **self.attributes,
                'openinference.span.kind': 'LLM',
                'marie.model.call': self.model_calls,
            },
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            if visit:
                span.set_attribute('marie.visit_id', visit)
            if model or self.model_id:
                span.set_attribute('llm.model_name', model or self.model_id)
            capture = (
                not self.private_board
                and span.is_recording()
                and current_telemetry_scope() is not None
            )
            if capture:
                record_content(span, request=_model_messages(body))
            try:
                reply = await complete(body)
            except (Exception, asyncio.CancelledError) as exc:
                span.set_status(StatusCode.ERROR, type(exc).__name__)
                raise
            if capture:
                record_content(span, response=_model_messages(reply, reply=True))
            span.set_status(StatusCode.OK)
        self.model_ms.append(elapsed_ms(start))
        self.logger.info(
            '[agent] Model response #%d duration_ms=%d',
            self.model_calls,
            self.model_ms[-1],
        )
        self.stage = 'execution'
        return reply

    def finish(self, status: str, error: Exception | None = None) -> None:
        details = [f'duration_ms={elapsed_ms(self.started)}']
        if self.model_calls:
            details.append(f'model_calls={self.model_calls}')
        details.append(f'tool_calls={self.tool_calls}')
        for key, label in (
            ('inputTokens', 'input_tokens'),
            ('outputTokens', 'output_tokens'),
            ('totalTokens', 'total_tokens'),
        ):
            if key in self.usage:
                details.append(f'{label}={self.usage[key]}')
        if error is not None:
            details.extend([f'stage={self.stage}', f'error={type(error).__name__}'])
            if isinstance(error, HTTPStatusError):
                details.append(f'http_status={error.response.status_code}')
        log = self.logger.warning if error is not None else self.logger.info
        log('[agent] Run %s %s', status, ' '.join(details))


@contextmanager
def track_run(logger: Logger, item: Allocation) -> Iterator[AgentProgress]:
    """Propagate the worker logger and counters to child tasks under the job MDC."""
    run = AgentProgress(logger)
    token = current_run.set(run)
    try:
        logger.info(
            '[agent] Run started agent_id=%s attempt=%s dag_id=%s',
            item.binding.target.agent_id,
            item.claim.claim_input.run_attempt_id,
            item.dag_id,
        )
        yield run
    finally:
        current_run.reset(token)
