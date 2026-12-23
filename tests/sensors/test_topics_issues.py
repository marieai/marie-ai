"""Exercise automatic schedule transitions without a model or live scheduler."""

import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from marie.sensors.context import SensorEvaluationContext
from marie.sensors.daemon.worker import SensorWorker
from marie.sensors.definitions import schedule_sensor
from marie.sensors.topics_issues import (
    FAILURE,
    TARGET,
    IssueSchedule,
    IssueWorker,
    finalize,
    packet,
    verified_report,
)
from marie.sensors.types import SensorType


def sensor() -> dict:
    return {
        'id': str(uuid4()),
        'name': 'investigate',
        'sensor_type': 'schedule',
        'config': {'cron': '30 * * * *', 'timezone': 'UTC', 'subtype': TARGET},
        'target_job_name': TARGET,
    }


def test_workers_do_not_claim_each_others_sensors() -> None:
    managed = sensor()
    normal = {**managed, 'target_job_name': 'extract'}
    assert IssueWorker({}).accepts_sensor(managed)
    assert not SensorWorker({}).accepts_sensor(managed)
    assert not IssueWorker({}).accepts_sensor(normal)
    assert SensorWorker({}).accepts_sensor(normal)


@pytest.mark.asyncio
async def test_schedule_skips_empty_or_already_processed_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return datetime(2026, 12, 23, 14, 32, tzinfo=timezone.utc)

    monkeypatch.setattr(schedule_sensor, 'datetime', Clock)
    schedule = IssueSchedule(sensor())
    binding = {
        'agent_id': uuid4(),
        'workspace_id': uuid4(),
        'organization_id': uuid4(),
        'package_digest': 'v1',
    }
    rows = [{'id': str(uuid4()), 'state': 'failed'}]
    storage = AsyncMock()
    context = SensorEvaluationContext(
        schedule.sensor_id,
        'issues',
        SensorType.SCHEDULE,
        cursor='2026-12-23T13:30:00+00:00',
        resources={'postgres_pool': storage},
    )
    storage.fetchrow.return_value = binding
    storage.fetch.return_value = []
    empty = await schedule.evaluate(context)
    assert not empty.has_run_requests() and empty.cursor == '2026-12-23T14:30:00+00:00'
    storage.fetch.return_value = rows
    for state, prior, due in [
        ('running', [], False),
        ('verified', rows, False),
        ('verified', [], True),
        ('failed', rows, True),
    ]:
        storage.fetchrow.side_effect = [
            binding,
            {'package_digest': 'v1', 'status': state, 'evidence': prior},
        ]
        result = await schedule.evaluate(context)
        assert result.has_run_requests() is due
        if due:
            (request,) = result.run_requests
            assert (
                request.run_key
                == f'schedule:{schedule.sensor_id}:2026-12-23T14:30:00+00:00'
            )
            assert 'findings' not in request.run_config
    context.cursor = result.cursor
    assert not (await schedule.evaluate(context)).has_run_requests()
    context.cursor = '2026-12-23T13:30:00+00:00'
    storage.fetchrow.side_effect = [None]
    with pytest.raises(PermissionError):
        await schedule.evaluate(context)


@pytest.mark.asyncio
async def test_verification_checks_evidence_and_never_publishes_inconsistent_answers() -> (
    None
):
    rows = [
        {'id': str(uuid4()), 'state': state}
        for state in ('failed', 'failed', 'completed')
    ]
    assert packet(rows)['findings'][2] == {'traceId': 'J3', 'symptom': None}
    assert rows[0]['id'] not in json.dumps(packet(rows))
    issue = {
        'symptom': FAILURE,
        'traceIds': ['J1', 'J2'],
        'distinctTraceCount': 2,
        'hypothesis': None,
        'nextTest': None,
    }
    report = {
        'issues': [issue],
        'unaffectedTraceIds': ['J3'],
        'isolatedTraceIds': [],
        'limitations': [],
    }
    assert verified_report(rows, json.dumps(report)) == report
    pool = AsyncMock()
    pool.fetch.return_value = [
        {
            'dag_id': uuid4(),
            'state': 'completed',
            'answer': json.dumps({**report, 'issues': [{**issue, **change}]}),
            'evidence': rows,
        }
        for change in (
            {'traceIds': ['J1', 'J1']},
            {'distinctTraceCount': 3},
            {'symptom': 'fabricated'},
        )
    ]
    await finalize(pool)
    assert pool.execute.await_count == 3
    assert all(
        call.args[1:3] == ('invalid', None) for call in pool.execute.await_args_list
    )
