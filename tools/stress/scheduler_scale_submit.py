"""HTTP submission for the scheduler scale fixture."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import aiohttp
from gateway_e2e_stresser import GatewayE2EStresser, JobRun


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
) -> AsyncIterator[Callable[[int, str, int, str], Awaitable[str]]]:
    """Share an HTTP session while submitting fixture DAGs under bearer-token scope."""
    clients: dict[tuple[int, str], _FixtureStresser] = {}
    async with aiohttp.ClientSession() as session:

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
                    timeout=20,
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
            if not result.success or not result.job_id:
                error_type = result.error_type or 'MISSING_JOB_ID'
                raise RuntimeError(f'Fixture submission {index} failed ({error_type})')
            return result.job_id

        yield submit
