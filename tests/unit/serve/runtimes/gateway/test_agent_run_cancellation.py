from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest

from marie.auth.api_key_manager import APIKeyManager, KeyGenerator
from marie.serve.runtimes.gateway.marie import agent_run_commands
from marie.types_core.request.data import DataRequest
from tests.unit.serve.runtimes.gateway.test_marie_gateway_submission import (
    build_gateway,
)


@pytest.fixture
def cancellation(monkeypatch: pytest.MonkeyPatch) -> tuple:
    monkeypatch.setattr(APIKeyManager, '_keys', {})
    gateway, _ = build_gateway()
    org, job, actor = (uuid4() for _ in range(3))
    key = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(
        dict(
            name='studio', api_key=key, scopes=['job:cancel'], organization_id=str(org)
        )
    )
    request = dict(
        action_type='command',
        command='agent_run',
        action='cancel',
        job_id=str(job),
        organization_id=str(org),
        requested_by=str(actor),
        reason='  Input superseded  ',
        api_key=key,
    )
    gateway.job_scheduler.repository.get_job_by_id = AsyncMock(return_value=None)
    monkeypatch.setattr(
        agent_run_commands,
        'request_agent_cancellation',
        AsyncMock(
            return_value={
                'state': 'cancelled',
                'job_id': str(job),
                'run_attempt_id': None,
            }
        ),
    )
    return gateway, request


async def command(gateway, fields: dict) -> dict:
    req = DataRequest()
    req.parameters = {'invoke_action': fields}
    return (await gateway.decode_request(req)).parameters


async def test_cancel_forwards_only_bound_org_and_specific_job(
    cancellation: tuple,
) -> None:
    gateway, request = cancellation
    attempt = uuid4()
    reply = await command(gateway, {**request, 'run_attempt_id': str(attempt)})
    assert reply['status'] == 'ok'
    assert reply['state'] == 'cancelled'
    agent_run_commands.request_agent_cancellation.assert_awaited_once_with(
        gateway.job_scheduler.repository,
        organization_id=UUID(request['organization_id']),
        job_id=UUID(request['job_id']),
        requested_by=UUID(request['requested_by']),
        reason='Input superseded',
        run_attempt_id=attempt,
        run_created_at=None,
    )
    gateway.job_scheduler.repository.get_default_job_organization.assert_not_awaited()


@pytest.mark.parametrize(
    'field,value,code',
    [
        ('organization_id', str(uuid4()), 'forbidden'),
        ('requested_by', 'bad', 'invalid_request'),
        ('reason', ' ', 'invalid_request'),
        ('reason', 'x' * 501, 'invalid_request'),
        ('job_id', '*', 'invalid_request'),
        ('run_attempt_id', 'latest', 'invalid_request'),
        ('dag_id', str(uuid4()), 'invalid_request'),
    ],
)
async def test_invalid_cancel_does_not_reach_scheduler(
    cancellation: tuple, field: str, value: str, code: str
) -> None:
    gateway, request = cancellation
    reply = await command(gateway, {**request, field: value})
    assert reply['code'] == code
    agent_run_commands.request_agent_cancellation.assert_not_awaited()


async def test_submit_only_token_cannot_cancel(cancellation: tuple) -> None:
    gateway, request = cancellation
    key = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(
        dict(name='submit', api_key=key, organization_id=request['organization_id'])
    )
    assert (await command(gateway, {**request, 'api_key': key}))['code'] == 'forbidden'
    agent_run_commands.request_agent_cancellation.assert_not_awaited()


def test_user_token_cannot_delegate_cancel() -> None:
    with pytest.raises(ValueError, match='service'):
        APIKeyManager.add_key(
            dict(
                name='user',
                api_key=KeyGenerator.generate_key('mau_'),
                scopes=['job:cancel'],
            )
        )


async def test_unbound_service_uses_only_verified_default(cancellation: tuple) -> None:
    gateway, request = cancellation
    key = KeyGenerator.generate_key('mas_')
    APIKeyManager.add_key(
        dict(name='default studio', api_key=key, scopes=['job:cancel'])
    )
    repo = gateway.job_scheduler.repository
    request['api_key'] = key
    assert (await command(gateway, request))['code'] == 'forbidden'
    agent_run_commands.request_agent_cancellation.assert_not_awaited()
    repo.get_default_job_organization.return_value = UUID(request['organization_id'])
    assert (await command(gateway, request))['status'] == 'ok'
    repo.get_default_job_organization.side_effect = ValueError('no default')
    assert (await command(gateway, request))['code'] == 'forbidden'


@pytest.mark.parametrize(
    'error,code',
    [(LookupError(), 'not_found'), (ValueError('stale attempt'), 'conflict')],
)
async def test_unavailable_or_raced_job(
    cancellation: tuple, error: Exception, code: str
) -> None:
    gateway, request = cancellation
    agent_run_commands.request_agent_cancellation.side_effect = error
    assert (await command(gateway, request))['code'] == code
