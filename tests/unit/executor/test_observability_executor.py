from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest

from marie.executor.observability_executor import Deployment, ScheduledLogs
from marie.query_planner.base import QueryPlanRegistry
from marie.query_planner.builtin import register_all_known_planners
from marie.query_planner.model import QueryPlannersConf
from marie.scheduler.planner_util import query_plan_work_items
from marie.sensors.context import SensorEvaluationContext
from marie.sensors.daemon.worker import build_work_info
from marie.sensors.definitions.schedule_sensor import ScheduleSensor
from marie.sensors.types import SensorType

EVENT = {
    'service_name': 'gateway',
    'severity_text': 'ERROR',
    'attributes': {'route': '/health'},
}
PARAMS = dict(job_id=str(uuid4()), run_attempt_id=str(uuid4()), run_owner='worker')


@pytest.fixture(scope='module', autouse=True)
def registry() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        for name in ('_plans', '_metadata', '_id_to_name'):
            patch.setattr(QueryPlanRegistry, name, {})
        patch.setattr(QueryPlanRegistry, '_init_result', None)
        patch.setattr(QueryPlanRegistry, '_external_modules_loaded', False)
        register_all_known_planners(QueryPlannersConf(planners=[]))
        yield


@pytest.fixture
async def scheduled(tmp_path: Path) -> tuple[ScheduledLogs, dict]:
    sid = str(uuid4())
    binding = dict(organization_id=str(uuid4()), pipeline='errors', revision='a' * 64)
    timing = {'cron': '*/15 * * * *', 'timezone': 'UTC'}
    source = dict(
        type='scheduled_query',
        stream='error_logs',
        service='gateway',
        windowMinutes=15,
        delayMinutes=2,
        **timing,
    )
    deployment = Deployment(**binding, source=source)
    config = dict(**timing, run_config=binding)
    sensor = ScheduleSensor(
        dict(
            id=sid,
            name='errors',
            target_job_name='observability_log_query',
            config=config,
        )
    )
    context = SensorEvaluationContext(
        sid,
        'errors',
        SensorType.SCHEDULE,
        cursor=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
    )
    request = (await sensor.evaluate(context)).run_requests[0]
    info = build_work_info(request, sid, 'errors', request.job_name, None)
    _, items = query_plan_work_items(info)
    [item] = items
    assert item.data['metadata']['on'] == 'observability_executor://run_pipeline'
    assert item.data['metadata']['ref_id'] == request.run_key
    password = tmp_path / 'reader'
    password.write_text(
        json.dumps({'password': uuid4().hex, 'secret_ref': 'secrets:reader'})
    )
    ingress = tmp_path / 'ingress'
    ingress.write_text(uuid4().hex)
    principal = (
        'orgq_' + sha256(f'{deployment.organization_id}/1'.encode()).hexdigest()[:32]
    )
    row = dict(
        data=item.data,
        config=config,
        id=uuid4(),
        principal=principal,
        revision=1,
        secret_ref='secrets:reader',
        qualification_ref='b' * 64,
    )
    pool = AsyncMock()
    pool.fetchrow.return_value = row
    return ScheduledLogs(
        pool, UUID(sid), deployment, 'https://reader.test', password, ingress
    ), row


async def test_schedule_to_vector_retry(scheduled: tuple) -> None:
    logs, row = scheduled
    tick = datetime.fromisoformat(row['data']['run_config']['scheduled_at'])
    end = int(tick.timestamp() * 1000) - 120000
    batches = []

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.host == 'reader.test':
            assert int(req.url.params['param_start_ms']) == end - 900000
            assert int(req.url.params['param_end_ms']) == end
            assert req.url.params['param_service'] == 'gateway'
            assert (
                b'workspace_query.error_logs' in req.content
                and b'Body' not in req.content
            )
            return httpx.Response(200, json={'rows': 2, 'data': [EVENT, EVENT]})
        assert req.url.host == '127.0.0.1' and 'authorization' in req.headers
        batches.append([json.loads(line) for line in req.content.splitlines()])
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        result = await logs.run(
            dict(PARAMS, scheduled_at='ignored', sql='ignored'), client
        )
        assert await logs.run(PARAMS, client) == result
    assert result['submitted_rows'] == 2 and 'gateway' not in str(result)
    assert batches[0] == batches[1]
    assert batches[0][0]['delivery_id'] != batches[0][1]['delivery_id']


@pytest.mark.parametrize(
    'kind',
    ['receipt', 'reader', 'revision', 'cron', 'trigger', 'sensor', 'key', 'rotation'],
)
async def test_invalid_authority_never_reads(scheduled: tuple, kind: str) -> None:
    logs, row = scheduled
    if kind == 'receipt':
        logs.pool.fetchrow.return_value = None
    elif kind == 'reader':
        row['principal'] = 'other'
    elif kind == 'rotation':
        row['secret_ref'] = 'secrets:rotated'
    elif kind == 'revision':
        row['data']['run_config']['revision'] = 'c' * 64
    elif kind == 'cron':
        row['config']['cron'] = '0 0 * * *'
    else:
        row['data'][{'sensor': 'sensor_id', 'key': 'run_key'}.get(kind, kind)] = 'other'
    with pytest.raises(PermissionError):
        await logs.run(PARAMS, None)


@pytest.mark.parametrize(
    'kind', ['revoked', 'truncated', 'unexpected', 'over_limit', 'negative_ack']
)
async def test_fail_closed(scheduled: tuple, kind: str) -> None:
    logs, row = scheduled
    data = [EVENT]
    if kind == 'revoked':
        logs.pool.fetchrow.side_effect = [row, None]
    if kind == 'over_limit':
        data *= 10001
    if kind == 'unexpected':
        data.append(dict(EVENT, Body='sensitive'))

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.host == 'reader.test':
            return httpx.Response(
                200, json={'rows': len(data) + (kind == 'truncated'), 'data': data}
            )
        assert kind == 'negative_ack'
        return httpx.Response(503, text='sensitive')

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises((RuntimeError, PermissionError)) as error:
            await logs.run(PARAMS, client)
        assert 'sensitive' not in str(error.value)


async def test_revocation_after_first_batch_stops_delivery(scheduled: tuple) -> None:
    logs, row = scheduled
    logs.pool.fetchrow.side_effect = [row, row, None]
    sizes = []

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.host == 'reader.test':
            return httpx.Response(200, json={'rows': 501, 'data': [EVENT] * 501})
        sizes.append(len(req.content.splitlines()))
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(PermissionError):
            await logs.run(PARAMS, client)
    assert sizes == [500]


async def test_byte_limit_before_vector(scheduled: tuple) -> None:
    logs, _ = scheduled

    def handle(req: httpx.Request) -> httpx.Response:
        assert req.url.host == 'reader.test'
        return httpx.Response(200, content=b'x' * (8 * 1024 * 1024 + 1))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(RuntimeError, match='byte limit'):
            await logs.run(PARAMS, client)
