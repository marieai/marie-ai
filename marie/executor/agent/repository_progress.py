"""Content-free console progress for one admitted repository-agent attempt."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from logging import Logger
from time import monotonic

from httpx import HTTPStatusError

from marie.executor.agent.sandbox_provider import Allocation

current_run: ContextVar[AgentProgress | None] = ContextVar(
    'agent_progress', default=None
)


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

    async def relay(
        self, complete: Callable[[bytes], Awaitable[bytes]], body: bytes
    ) -> bytes:
        self.model_calls += 1
        self.stage = 'model'
        self.logger.info('[agent] Model request #%d', self.model_calls)
        start = monotonic()
        reply = await complete(body)
        self.logger.info(
            '[agent] Model response #%d duration_ms=%d',
            self.model_calls,
            elapsed_ms(start),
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
