"""Compute Engine API simulation, including uncertain creates."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from deploy.marie_sandbox.gce import channel
from marie.executor.agent.sandbox_contracts import (
    Claim,
    ClaimInput,
    load_deployment,
    resolve_binding,
)
from marie.executor.agent.sandbox_gce import GCEConfig, GCEProvider
from marie.executor.agent.sandbox_provider import Allocation, Observation


class Compute:
    vm = None
    disk = None
    error = None
    pending = False
    insert_calls = 0
    deletes = 0

    def __init__(self, data: dict):
        self.data = data
        self.cert = channel.certificate()[1]
        self.ops = {}

    async def request(self, method, path, *, body=None, **params):
        if method == 'POST':
            self.insert_calls += 1
            assert body['name'] == self.data['gce_name']
            assert params['requestId'] == self.data['insert_uuid']
            self.vm = body
            self.vm.update(id='42', status='RUNNING')
            self.vm['machineType'] = '/projects/example/' + body['machineType']
            (interface,) = body['networkInterfaces']
            interface.update(
                networkIP='10.0.0.2', subnetwork='/' + interface['subnetwork']
            )
            self.disk = dict(
                name=body['name'], labels=body['labels'], sourceImageId='123', id='1234'
            )
            body['disks'][0]['source'] = '/disks/' + body['name']
            self.ops['insert'] = dict(
                name='operation-insert',
                operationType='insert',
                status='DONE',
                targetId='42',
                targetLink='/instances/' + body['name'],
                clientOperationId=params['requestId'],
            )
            if self.error:
                self.ops['insert']['error'] = {'errors': [{'code': self.error}]}
                self.vm = self.disk = None
            raise OSError('lost response')
        if method == 'DELETE':
            suffix = f'_{self.deletes}' if self.deletes else ''
            assert params['requestId'] == self.data['delete_uuid' + suffix]
            assert params['requestId'] not in {
                op['clientOperationId'] for op in self.ops.values()
            }
            assert self.data['delete_started' + suffix]
            self.deletes += 1
            assert self.vm['id'] == '42'
            self.ops['delete' + suffix] = dict(
                name='operation-delete' + suffix.replace('_', 'a'),
                operationType='delete',
                status='PENDING' if self.pending else 'DONE',
                targetId='42',
                targetLink='/instances/' + self.vm['name'],
                clientOperationId=params['requestId'],
            )
            if not self.pending:
                self.vm = self.disk = None
            return self.ops['delete' + suffix]
        if path.endswith('/getGuestAttributes'):
            return {
                'queryValue': {
                    'items': [{'namespace': 'marie', 'key': 'tls', 'value': self.cert}]
                }
            }
        if path.startswith('instances/'):
            return self.vm
        if path.startswith('disks/'):
            return self.disk
        if path == 'operations':
            return {
                'items': [
                    op
                    for op in self.ops.values()
                    if op['clientOperationId'] in params['filter']
                ]
            }
        return next(
            op for op in self.ops.values() if path == 'operations/' + op['name']
        )


@pytest.fixture
def attempt():
    cfg = GCEConfig(
        project='example',
        zone='us-central1-a',
        subnet='private',
        machine_type='t2a-standard-4',
        image='sandbox',
        image_id='123',
        release_digest='a' * 64,
        startup_seconds=5,
        network_tag='private',
    )
    deployment = load_deployment(
        Path('tests/fixtures/sandbox/application.yml').read_text()
    )
    deployment = type(deployment).model_validate(
        {
            **deployment.model_dump(),
            'runtime': dict(provider='gce', profile='test', profile_digest=cfg.digest),
        }
    )
    route = 'agent_executor://agent/execute'
    binding = resolve_binding(deployment, route, 'python', organization_id=uuid4())
    claim = Claim.bind(
        ClaimInput(
            job_id=uuid4(),
            run_attempt_id=uuid4(),
            run_owner='owner',
            organization_id=binding.organization_id,
            route=route,
            dispatch_epoch=1,
            host_id='worker',
            worker_incarnation=uuid4(),
            input_digest='0' * 64,
        ),
        binding,
    )
    data = {}

    async def remember(fields):
        data.update(fields)

    item = Allocation(
        claim, binding, datetime.now(UTC) + timedelta(seconds=60), data, remember
    )
    api = Compute(data)
    return GCEProvider(deployment, cfg, api=api), item, api


async def test_lost_insert_reply(attempt) -> None:
    provider, item, api = attempt
    await provider.start(item)
    assert await provider.inspect(item) == Observation.LIVE
    assert item.provider_data['instance_id'] == '42'
    assert (
        api.vm['serviceAccounts'] == []
        and 'accessConfigs' not in api.vm['networkInterfaces'][0]
    )
    assert api.vm['scheduling']['instanceTerminationAction'] == 'DELETE'
    boot = json.loads(api.vm['metadata']['items'][-1]['value'])
    assert 'PRIVATE' not in str(boot) and 'task' not in boot
    with pytest.raises(ValueError):
        await provider.start(item)
    api.vm['id'] = '43'
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert (api.insert_calls, len(api.ops), api.deletes) == (1, 1, 0)


async def test_pin_swap_before_transfer(attempt, monkeypatch) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.cert = channel.certificate()[1]
    monkeypatch.setattr(
        channel, 'exchange', lambda *_: pytest.fail('transferred input')
    )
    with pytest.raises(ValueError, match='changed'):
        await provider.invoke(item, b'input')
    assert await provider.dispose(item) == Observation.DISPOSED


@pytest.mark.parametrize('error', ['QUOTA_EXCEEDED', 'ZONE_RESOURCE_POOL_EXHAUSTED'])
async def test_insert_failure(attempt, error) -> None:
    provider, item, api = attempt
    api.error = error
    with pytest.raises(RuntimeError):
        await provider.start(item)
    assert item.provider_data['gce_error'] == error
    assert await provider.dispose(item) == Observation.DISPOSED
    assert api.deletes == 0


async def test_worker_loss_and_delayed_delete(attempt) -> None:
    provider, item, api = attempt
    await item.remember(provider._intent(item))
    assert await provider.dispose(item) == Observation.UNKNOWN
    with pytest.raises(OSError):
        await api.request(
            'POST',
            'instances',
            body=provider._body(item, {}),
            requestId=item.provider_data['insert_uuid'],
        )
    recovery = GCEProvider(provider.deployment, provider.profile, api=api)
    api.pending = True
    assert await recovery.dispose(item) == Observation.UNKNOWN
    api.vm = None
    api.ops['delete']['status'] = 'DONE'
    assert await recovery.dispose(item) == Observation.UNKNOWN
    api.disk = None
    assert await recovery.dispose(item) == Observation.DISPOSED
    assert api.deletes == 1


async def test_unapproved_config_and_short_deadline(attempt) -> None:
    provider, item, api = attempt
    with pytest.raises(ValidationError):
        type(item.binding.runtime)(**item.binding.runtime.model_dump(), project='other')
    with pytest.raises(ValueError):
        GCEProvider(
            provider.deployment, provider.profile.model_copy(update={'image_id': '456'})
        )
    with pytest.raises(TimeoutError):
        await provider.start(
            Allocation(item.claim, item.binding, datetime.now(UTC), {}, item.remember)
        )
    assert api.insert_calls == 0


async def test_disk_substitution_quarantined(attempt) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.disk['sourceImageId'] = '999'
    with pytest.raises(ValueError, match='image substitution'):
        await provider.invoke(item, b'input')
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 0


async def test_lost_delete_reply(attempt, monkeypatch) -> None:
    provider, item, api = attempt
    await provider.start(item)
    request = api.request

    async def lost(method, path, **params):
        result = await request(method, path, **params)
        if method == 'DELETE':
            raise OSError('lost reply')
        return result

    monkeypatch.setattr(api, 'request', lost)
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert await provider.dispose(item) == Observation.DISPOSED
    assert api.deletes == 1


async def test_unexpected_disk_prevents_automatic_deletion(attempt) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.vm['disks'].append({'autoDelete': True, 'source': '/disks/unrelated'})
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 0


@pytest.mark.parametrize('fragment', ['canary.yml', 'plugin-canary.yml'])
async def test_profile_directory_is_digest_pinned(
    fragment: str, sandbox_releases: Path
) -> None:
    folder = Path('deploy/marie_sandbox/gce')
    deployment = load_deployment((folder / fragment).read_text())
    provider = GCEProvider.from_directory(deployment, sandbox_releases)
    assert await provider.available()


async def test_worker_crash_before_delete_request(attempt) -> None:
    provider, item, api = attempt
    await provider.start(item)
    await item.remember({'delete_started': True})
    recovery = GCEProvider(provider.deployment, provider.profile, api=api)
    assert await recovery.dispose(item) == Observation.DISPOSED
    assert api.deletes == 1


async def test_delete_operation_without_intent_remains_quarantined(attempt) -> None:
    provider, item, api = attempt
    await provider.start(item)
    await item.remember({'delete_operation': 'orphan'})
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 0


@pytest.mark.asyncio
async def test_gce_unknown_insert_does_not_release_quota(attempt: Any) -> None:
    provider, item, api = attempt
    await item.remember(provider._intent(item))
    for _ in range(2):
        assert await provider.dispose(item) == Observation.UNKNOWN
    assert not api.insert_calls and not api.deletes


@pytest.mark.asyncio
async def test_gce_confirmed_delete_failure_allows_retry(attempt: Any) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.pending = True
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 1
    api.ops['delete'].update(
        status='DONE', error={'errors': [{'code': 'INTERNAL_ERROR'}]}
    )
    api.pending = False
    assert await provider.dispose(item) == Observation.UNKNOWN
    recovered = GCEProvider(provider.deployment, provider.profile, api=api)
    assert await recovered.dispose(item) == Observation.DISPOSED
    assert api.deletes == 2
    assert item.provider_data['delete_operation'] == 'operation-delete'
    assert item.provider_data['delete_operation_1'] == 'operation-deletea1'


@pytest.mark.parametrize('change', ['disk', 'instance', 'permanent', 'foreign_target'])
async def test_no_delete_retry_without_matching_ownership_and_transient_error(
    attempt: Any, change: str
) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.pending = True
    assert await provider.dispose(item) == Observation.UNKNOWN
    code = 'PERMISSION_DENIED' if change == 'permanent' else 'INTERNAL_ERROR'
    api.ops['delete'].update(status='DONE', error={'errors': [{'code': code}]})
    if change == 'foreign_target':
        api.ops['delete']['targetId'] = '43'
    assert await provider.dispose(item) == Observation.UNKNOWN
    if change == 'disk':
        api.disk['id'] = '1235'
    if change == 'instance':
        api.vm['id'] = '43'
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 1


async def test_gce_delete_retries_are_bounded(attempt: Any) -> None:
    provider, item, api = attempt
    await provider.start(item)
    api.pending = True
    for index in range(3):
        assert await provider.dispose(item) == Observation.UNKNOWN
        assert api.deletes == index + 1
        suffix = f'_{index}' if index else ''
        api.ops['delete' + suffix].update(
            status='DONE', error={'errors': [{'code': 'INTERNAL_ERROR'}]}
        )
        assert await provider.dispose(item) == Observation.UNKNOWN
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 3


async def test_incomplete_delete_listing_retains_quota(
    attempt: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, item, api = attempt
    await provider.start(item)
    await item.remember({'delete_started': True})
    request = api.request

    async def partial(method: str, path: str, **params: Any) -> dict | None:
        if path == 'operations':
            return {'nextPageToken': 'more'}
        return await request(method, path, **params)

    monkeypatch.setattr(api, 'request', partial)
    assert await provider.dispose(item) == Observation.UNKNOWN
    assert api.deletes == 0
