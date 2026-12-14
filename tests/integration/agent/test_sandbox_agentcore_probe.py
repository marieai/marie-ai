"""Explicitly opted-in Box feasibility probe against an authorized test runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from marie.executor.agent.box_runtime import AgentCoreRuntime
from marie.executor.agent.sandbox_contracts import AgentCoreProfile, load_deployment


async def test_agentcore_box_probe() -> None:
    source = os.getenv('MARIE_AUTHORIZED_AGENTCORE_PROBE')
    if not source:
        pytest.skip('requires an approved application-only AgentCore test deployment')
    deployment = load_deployment(Path(source).read_text())
    assert isinstance(deployment.runtime, AgentCoreProfile)
    assert deployment.runtime.qualifier != 'DEFAULT'
    assert deployment.runtime.runtime_arn == os.environ['MARIE_AUTHORIZED_PROBE_ARN']
    assert deployment.image_digest == os.environ['MARIE_AUTHORIZED_PROBE_DIGEST']
    assert [p.selector for p in deployment.bindings] == ['python']
    # The image always has this file outside the python profile read grants.
    task = """
import socket
try:
    open('/opt/workloads/python/box.toml','rb').read(1)
except PermissionError:
    pass
else:
    raise RuntimeError('setup sentinel readable')
try:
    socket.create_connection(('192.0.2.1',443),timeout=1)
except PermissionError:
    pass
else:
    raise RuntimeError('socket was not denied')
print(6*7,end='')
"""
    body = json.dumps(
        dict(
            workload='python',
            task=task,
            system_message='Execute the synthetic Box probe.',
        )
    ).encode()
    runtime = AgentCoreRuntime(deployment.runtime, deployment.timeout_seconds)
    assert await runtime.invoke(str(uuid4()), body) == '42'
