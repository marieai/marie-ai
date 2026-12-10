"""HTTP submission for the scheduler scale fixture."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Any
from uuid import uuid4

import aiohttp
from gateway_e2e_stresser import GatewayE2EStresser, JobRun

_SUBMIT_TIMEOUT_SECONDS = 20


@dataclass(slots=True)
class _RequestTiming:
    start: float = field(default_factory=monotonic)
    since: float = field(init=False)
    phase: str = 'preparing'
    pool_seconds: float = 0.0
    connect_seconds: float = 0.0

    def __post_init__(self) -> None:
        self.since = self.start

    def mark(self, phase: str) -> None:
        now = monotonic()
        if self.phase == 'pool_wait':
            self.pool_seconds += now - self.since
        elif self.phase == 'connecting':
            self.connect_seconds += now - self.since
        self.phase, self.since = phase, now

    def failure_details(self) -> str:
        now = monotonic()
        current = now - self.since
        pool = self.pool_seconds + (current if self.phase == 'pool_wait' else 0.0)
        connect = self.connect_seconds + (
            current if self.phase == 'connecting' else 0.0
        )
        return (
            f'phase={self.phase} elapsed_ms={round(1000 * (now - self.start))} '
            f'phase_ms={round(1000 * current)} pool_ms={round(1000 * pool)} '
            f'connect_ms={round(1000 * connect)}'
        )


_request_timing: ContextVar[_RequestTiming] = ContextVar('scale_submit_timing')


def _submit_trace() -> aiohttp.TraceConfig:
    # The shared stresser owns the POST, so bind trace callbacks to its submitting task.
    config = aiohttp.TraceConfig(
        trace_config_ctx_factory=lambda **_: _request_timing.get()
    )

    def mark(phase: str):
        async def record(_session, timing: _RequestTiming, _params) -> None:
            timing.mark(phase)

        return record

    config.on_request_start.append(mark('acquiring_connection'))
    config.on_connection_queued_start.append(mark('pool_wait'))
    config.on_connection_queued_end.append(mark('acquiring_connection'))
    config.on_connection_create_start.append(mark('connecting'))
    config.on_connection_create_end.append(mark('connected'))
    config.on_connection_reuseconn.append(mark('connected'))
    config.on_request_headers_sent.append(mark('writing_request'))
    # The JSON write has started; only the server can confirm durable acceptance.
    config.on_request_chunk_sent.append(mark('awaiting_response'))
    config.on_request_end.append(mark('reading_response'))
    config.on_response_chunk_received.append(mark('response_read'))
    return config


class _FixtureStresser(GatewayE2EStresser):
    def _build_submit_request(
        self, run: JobRun, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        payload = super()._build_submit_request(run, metadata)
        action = payload['parameters']['invoke_action']
        action['action_type'] = 'invoke'
        action.pop('api_key', None)
        return payload


@asynccontextmanager
async def stress_submitter(
    queue_by_port: dict[int, str] | None = None,
    *,
    in_flight: int | None = None,
) -> AsyncIterator[Callable[[int, str, int, str], Awaitable[str]]]:
    """Share an HTTP session while submitting fixture DAGs under bearer-token scope."""
    clients: dict[tuple[int, str], _FixtureStresser] = {}
    if in_flight is not None and in_flight < 1:
        raise ValueError('in_flight must be positive')
    connector = aiohttp.TCPConnector(limit=in_flight) if in_flight is not None else None
    async with aiohttp.ClientSession(
        connector=connector, trace_configs=[_submit_trace()]
    ) as session:

        async def submit(port: int, token: str, index: int, run_id: str) -> str:
            key = (port, token)
            client = clients.get(key)
            if client is None:
                client = _FixtureStresser(
                    gateway_host='127.0.0.1',
                    gateway_port=port,
                    http_port=port,
                    protocol='http',
                    endpoint='/api/v1/invoke',
                    api_key=token,
                    queue_name='ha' if queue_by_port is None else queue_by_port[port],
                    planner='ha-suspension',
                    input_assets=[],
                    job_count=1,
                    run_time_seconds=None,
                    submit_concurrency=1,
                    submit_rate=1,
                    timeout=_SUBMIT_TIMEOUT_SECONDS,
                    terminal_timeout=90,
                    s3_config=None,
                    queue_config=None,
                    metadata_template=None,
                    template_job_name=None,
                    fault_profile='none',
                    project_id='ha',
                )
                client._http_session = session
                clients[key] = client

            run = JobRun(
                request_id=uuid4().hex,
                job_index=index,
                source_name='',
                source_path='',
                input_mode='fixture',
                s3_uri='',
                ref_id=str(index),
                ref_type='fixture',
                planner=client.planner,
                job_name=client.queue_name,
                fault_profile='none',
                stress_run_id=run_id,
            )
            timing = _RequestTiming()
            context = _request_timing.set(timing)
            try:
                result = await client._submit_http(
                    run,
                    {
                        'project_id': client.project_id,
                        'ref_type': run.ref_type,
                        'ref_id': run.ref_id,
                        'planner': run.planner,
                        'stress_run_id': run_id,
                    },
                )
            finally:
                _request_timing.reset(context)
            if not result.success or not result.job_id:
                error_type = result.error_type or 'MISSING_JOB_ID'
                raise RuntimeError(
                    f'Fixture submission {index} failed ({error_type}) {timing.failure_details()}'
                )
            return result.job_id

        yield submit
