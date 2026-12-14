"""Inspect redacted observations from the authorized scheduled canary after drain."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import UUID

import pytest

from marie.executor.agent.sandbox_contracts import AgentCoreProfile, load_deployment


def test_one_arn_four_sessions() -> None:
    report = os.getenv('MARIE_AGENTCORE_CANARY_REPORT')
    if not report:
        pytest.skip('requires the scheduled live AgentCore run and final inventory')
    deployment = load_deployment(
        Path(os.environ['MARIE_AGENTCORE_CANARY_DEPLOYMENT']).read_text()
    )
    assert isinstance(deployment.runtime, AgentCoreProfile)
    evidence = json.loads(Path(report).read_text())
    assert evidence['platform'] == 'V2'
    assert evidence['digest'] == deployment.image_digest
    assert evidence['cost_usd'] >= 0
    assert evidence['region'] == deployment.runtime.runtime_arn.split(':')[3]
    assert evidence['active_after_drain'] == 0
    attempts = evidence['attempts']
    assert len(attempts) >= 5
    session_ids = set()
    for row in attempts:
        assert UUID(row['job_id']).int > 0
        assert str(UUID(row['session'])) == row['attempt']
        assert row['session'] not in session_ids
        session_ids.add(row['session'])
        assert row['arn'] == deployment.runtime.runtime_arn
        assert row['qualifier'] == deployment.runtime.qualifier
        assert row['start_ms'] < row['stopped_ms']
        assert row['cleanup'] == 'confirmed'
        assert row['cleanup_ms'] <= 60000
        if row['kind'] != 'application' and row['published']:
            assert row['input_version'] and row['output_version']
    assert {'application', 'direct', 'box'} <= {
        row['kind'] for row in attempts if row['published']
    }
    assert (
        max(row['start_ms'] for row in attempts[:4])
        < min(row['stopped_ms'] for row in attempts[:4])
        <= attempts[4]['start_ms']
    )
    for check in (
        'cancellation',
        'concurrent_stop',
        'throttling',
        'worker_loss',
        'expiry',
        'stop_after_success',
        'isolation',
        'redaction',
        'rollback',
        'fenced_publication',
        'no_ambient_object_access',
        'callback_denied',
    ):
        assert evidence['checks'][check] is True
